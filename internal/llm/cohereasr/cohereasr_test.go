package cohereasr

import (
	"context"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// tiny is a small cohere_asr_v2 config: 40 mel frames of 16 bins give 5 positions, the
// convolution module's kernel is 5, the decoder has 2 kv heads for 4 query heads.
const tiny = `{"architectures": ["CohereAsrV2ForConditionalGeneration"], "model_type": "cohere_asr_v2",
	"encoder_config": {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 48,
		"hidden_act": "silu", "attention_bias": false, "mlp_bias": true, "rms_norm_eps": 1e-6,
		"rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "convolution_bias": true, "conv_kernel_size": 5,
		"subsampling_factor": 8, "subsampling_conv_channels": 4, "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
		"num_mel_bins": 16, "attention_output_bias": true, "feed_forward_residual_scale": 0.5, "qk_norm": true},
	"decoder_config": {"vocab_size": 48, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
		"num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 40, "hidden_act": "silu", "rms_norm_eps": 1e-6,
		"rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "attention_bias": false, "mlp_bias": false,
		"max_position_embeddings": 64},
	"vocab_size": 48, "tie_word_embeddings": true, "decoder_start_token_id": 40}`

const (
	frames = 40
	clip   = 29 // the clip's frames: 15, 8 and 4 of 5 positions after the stages
)

func tinyConfig(t *testing.T, edit string) *Config {
	t.Helper()
	js := tiny
	if edit != "" {
		from, to, _ := strings.Cut(edit, "→")
		if !strings.Contains(js, from) {
			t.Fatalf("%q is not in the config", from)
		}
		js = strings.Replace(js, from, to, 1)
	}
	c, err := ParseConfig([]byte(js))
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// weights is a synthetic checkpoint of the encoder, the cross program and the decoder, with the
// batch norms' running variances made positive.
type weights struct{ llm.Synthetic }

func newWeights(c *Config) weights {
	w := llm.NewSynthetic(&Encoder{c})
	for _, m := range []llm.Model{&Cross{c}, &Decoder{c}} {
		for n, s := range m.Tensors() {
			w[n] = s
		}
	}
	return weights{w}
}

func (w weights) Get(name string) ([]float32, []int, error) {
	v, s, err := w.Synthetic.Get(name)
	if err == nil && strings.HasSuffix(name, "running_var") {
		for i := range v {
			v[i] = 0.5 + v[i]
		}
	}
	return v, s, err
}

// r16 rounds to fp16.
func r16(x float64) float64 {
	return float64(mlpackage.Float16Value(mlpackage.Float16Bits(float32(x))))
}

// f16 reads a tensor rounded to fp16, as the program stores it.
func f16(t *testing.T, w llm.Weights, name string) []float64 {
	t.Helper()
	v, _, err := w.Get(name)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = r16(float64(x))
	}
	return out
}

func f64(t *testing.T, w llm.Weights, name string) []float64 {
	t.Helper()
	v, _, err := w.Get(name)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

// ref holds the fp64 operations of the reference forwards, written from
// modeling_cohere_asr_v2.py directly: an oracle independent of the program builder and the
// interpreter.
type ref struct {
	t   *testing.T
	w   llm.Weights
	eps float64
}

func (r ref) rmsNorm(x []float64, d int, name string) []float64 {
	g := f16(r.t, r.w, name)
	out := make([]float64, len(x))
	for row := 0; row < len(x)/d; row++ {
		var ms float64
		for _, a := range x[row*d : (row+1)*d] {
			ms += a * a
		}
		inv := 1 / math.Sqrt(ms/float64(d)+r.eps)
		for j := 0; j < d; j++ {
			out[row*d+j] = x[row*d+j] * inv * g[j]
		}
	}
	return out
}

// linear is nn.Linear (weight (out, in)), with its bias when bias is set.
func (r ref) linear(x []float64, name string, in, out int, bias bool) []float64 {
	wt := f16(r.t, r.w, name+".weight")
	var b []float64
	if bias {
		b = f16(r.t, r.w, name+".bias")
	}
	rows := len(x) / in
	y := make([]float64, rows*out)
	for i := 0; i < rows; i++ {
		for o := 0; o < out; o++ {
			var acc float64
			if b != nil {
				acc = b[o]
			}
			for k := 0; k < in; k++ {
				acc += x[i*in+k] * wt[o*in+k]
			}
			y[i*out+o] = acc
		}
	}
	return y
}

func silu(a float64) float64 { return a / (1 + math.Exp(-a)) }

func add(x, y []float64, s float64) []float64 {
	out := make([]float64, len(x))
	for i := range x {
		out[i] = x[i] + s*y[i]
	}
	return out
}

// rotate rotates x (rows of heads x hd) at positions pos0.. with rotate_half over each head.
func rotate(x []float64, heads, hd, pos0 int, theta float64) []float64 {
	out := make([]float64, len(x))
	rows := len(x) / (heads * hd)
	for p := 0; p < rows; p++ {
		for h := 0; h < heads; h++ {
			v := x[(p*heads+h)*hd : (p*heads+h+1)*hd]
			for j := 0; j < hd; j++ {
				f := float64(pos0+p) / math.Pow(theta, float64(2*(j%(hd/2)))/float64(hd))
				var rot float64
				if j < hd/2 {
					rot = -v[j+hd/2]
				} else {
					rot = v[j-hd/2]
				}
				out[(p*heads+h)*hd+j] = v[j]*math.Cos(f) + rot*math.Sin(f)
			}
		}
	}
	return out
}

// headNorm RMS normalizes each head of x (rows of heads x hd).
func (r ref) headNorm(x []float64, hd int, name string) []float64 { return r.rmsNorm(x, hd, name) }

// attention of q (rows of nh x hd) over k, v (rows of nkv x hd), query head j reading kv head j
// / (nh/nkv), query a seeing key b when visible(a, b).
func attention(q, k, v []float64, nh, nkv, hd int, visible func(a, b int) bool) []float64 {
	sq, sk := len(q)/(nh*hd), len(k)/(nkv*hd)
	ctx := make([]float64, sq*nh*hd)
	for h := 0; h < nh; h++ {
		kh := h / (nh / nkv)
		for a := 0; a < sq; a++ {
			scores := make([]float64, sk)
			m := math.Inf(-1)
			for b := 0; b < sk; b++ {
				if visible != nil && !visible(a, b) {
					scores[b] = math.Inf(-1)
					continue
				}
				var dot float64
				for j := 0; j < hd; j++ {
					dot += q[(a*nh+h)*hd+j] * k[(b*nkv+kh)*hd+j]
				}
				scores[b] = dot / math.Sqrt(float64(hd))
				m = math.Max(m, scores[b])
			}
			var z float64
			for b := range scores {
				scores[b] = math.Exp(scores[b] - m)
				z += scores[b]
			}
			for b := range scores {
				for j := 0; j < hd; j++ {
					ctx[(a*nh+h)*hd+j] += scores[b] / z * v[(b*nkv+kh)*hd+j]
				}
			}
		}
	}
	return ctx
}

// conv2d is nn.Conv2d with a 3x3 kernel, stride 2 and padding 1 over x (in channels, t, f),
// groups 1 (in = 1) or depthwise (groups = channels), giving (ch, ceil(t/2), ceil(f/2)).
func (r ref) conv2d(x []float64, name string, in, ch, t, f int) []float64 {
	wt, b := f16(r.t, r.w, name+".weight"), f16(r.t, r.w, name+".bias")
	t2, f2 := (t+1)/2, (f+1)/2
	y := make([]float64, ch*t2*f2)
	for c := 0; c < ch; c++ {
		src := c
		if in == 1 {
			src = 0
		}
		for i := 0; i < t2; i++ {
			for j := 0; j < f2; j++ {
				acc := b[c]
				for kt := 0; kt < 3; kt++ {
					for kf := 0; kf < 3; kf++ {
						ti, fi := 2*i+kt-1, 2*j+kf-1
						if ti < 0 || ti >= t || fi < 0 || fi >= f {
							continue
						}
						acc += wt[c*9+kt*3+kf] * x[(src*t+ti)*f+fi]
					}
				}
				y[(c*t2+i)*f2+j] = acc
			}
		}
	}
	return y
}

// pointwise2d is a 1x1 Conv2d over x (ch, t, f).
func (r ref) pointwise2d(x []float64, name string, ch, t, f int) []float64 {
	wt, b := f16(r.t, r.w, name+".weight"), f16(r.t, r.w, name+".bias")
	y := make([]float64, len(x))
	for o := 0; o < ch; o++ {
		for p := 0; p < t*f; p++ {
			acc := b[o]
			for i := 0; i < ch; i++ {
				acc += wt[o*ch+i] * x[i*t*f+p]
			}
			y[o*t*f+p] = acc
		}
	}
	return y
}

// maskTime zeroes x (ch, t, f) at times from valid on, as the subsampler masks each stage.
func maskTime(x []float64, ch, t, f, valid int) {
	for c := 0; c < ch; c++ {
		for i := valid; i < t; i++ {
			for j := 0; j < f; j++ {
				x[(c*t+i)*f+j] = 0
			}
		}
	}
}

// encoderRef is CohereAsrV2Encoder's forward over mel frames (time major) of which the first
// valid are the clip's: the hidden state entering each block (and the last block's output), the
// last hidden state after the final norm, and the positions of the clip.
func encoderRef(t *testing.T, c *Config, w llm.Weights, mel []float64, valid int) (hidden [][]float64, last []float64, clipPos int) {
	e := c.Enc
	r := ref{t, w, e.RMSNormEps}
	ch, mb := e.SubChannels, e.MelBins
	p := encPrefix + "pre_encode."
	x := make([]float64, frames*mb)
	copy(x, mel)
	for i := valid * mb; i < len(x); i++ {
		x[i] = 0
	}
	tl, fl := frames, mb
	h := r.conv2d(x, p+"conv.0", 1, ch, tl, fl)
	tl, fl, valid = (tl+1)/2, (fl+1)/2, (valid-1)/2+1
	maskTime(h, ch, tl, fl, valid)
	for i := range h {
		h[i] = silu(h[i])
	}
	for _, s := range []int{2, 5} {
		h = r.conv2d(h, fmt.Sprintf("%sconv.%d", p, s), ch, ch, tl, fl)
		tl, fl, valid = (tl+1)/2, (fl+1)/2, (valid-1)/2+1
		maskTime(h, ch, tl, fl, valid)
		h = r.pointwise2d(h, fmt.Sprintf("%sconv.%d", p, s+1), ch, tl, fl)
		maskTime(h, ch, tl, fl, valid)
		for i := range h {
			h[i] = silu(h[i])
		}
	}
	// (ch, t, f) -> (t, ch * f)
	n := tl
	flat := make([]float64, n*ch*fl)
	for i := 0; i < n; i++ {
		for cc := 0; cc < ch; cc++ {
			for j := 0; j < fl; j++ {
				flat[(i*ch+cc)*fl+j] = h[(cc*tl+i)*fl+j]
			}
		}
	}
	d, hd, nh := e.HiddenSize, e.HeadDim, e.NumHeads
	hs := r.linear(flat, p+"out", ch*fl, d, true)
	visible := func(a, b int) bool { return b < valid }
	ff := func(l string, x []float64) []float64 {
		g := r.linear(x, l+"gate_proj", d, e.IntermediateSize, true)
		u := r.linear(x, l+"up_proj", d, e.IntermediateSize, true)
		for i := range g {
			g[i] = silu(g[i]) * u[i]
		}
		return r.linear(g, l+"down_proj", e.IntermediateSize, d, true)
	}
	for i := 0; i < e.NumLayers; i++ {
		hidden = append(hidden, hs)
		l := encLayer(i)
		hs = add(hs, ff(l+"feed_forward1.", r.rmsNorm(hs, d, l+"norm_feed_forward1.weight")), 0.5)
		a := r.rmsNorm(hs, d, l+"norm_self_att.weight")
		at := l + "self_attn."
		q := rotate(r.headNorm(r.linear(a, at+"linear_q", d, nh*hd, false), hd, at+"q_norm.weight"), nh, hd, 0, e.Rope.Theta)
		k := rotate(r.headNorm(r.linear(a, at+"linear_k", d, nh*hd, false), hd, at+"k_norm.weight"), nh, hd, 0, e.Rope.Theta)
		v := r.linear(a, at+"linear_v", d, nh*hd, false)
		hs = add(hs, r.linear(attention(q, k, v, nh, nh, hd, visible), at+"linear_out", nh*hd, d, true), 1)
		// the convolution module
		cv := l + "conv."
		cx := r.rmsNorm(hs, d, l+"norm_conv.weight")
		pw := r.linear(cx, cv+"pointwise_conv1", d, 2*d, true)
		g := make([]float64, n*d)
		for pos := 0; pos < n; pos++ {
			for j := 0; j < d; j++ {
				if pos < valid {
					g[pos*d+j] = pw[pos*2*d+j] / (1 + math.Exp(-pw[pos*2*d+d+j]))
				}
			}
		}
		k5, dw, db := e.ConvKernel, f16(t, w, cv+"depthwise_conv.weight"), f16(t, w, cv+"depthwise_conv.bias")
		bw, bb := f64(t, w, cv+"batch_norm.weight"), f64(t, w, cv+"batch_norm.bias")
		mean, vr := f64(t, w, cv+"batch_norm.running_mean"), f64(t, w, cv+"batch_norm.running_var")
		y := make([]float64, n*d)
		for pos := 0; pos < n; pos++ {
			for j := 0; j < d; j++ {
				acc := db[j]
				for tap := 0; tap < k5; tap++ {
					s := pos + tap - k5/2
					if s >= 0 && s < n {
						acc += dw[j*k5+tap] * g[s*d+j]
					}
				}
				y[pos*d+j] = silu((acc-mean[j])/math.Sqrt(vr[j]+batchNormEps)*bw[j] + bb[j])
			}
		}
		hs = add(hs, r.linear(y, cv+"pointwise_conv2", d, d, true), 1)
		hs = add(hs, ff(l+"feed_forward2.", r.rmsNorm(hs, d, l+"norm_feed_forward2.weight")), 0.5)
	}
	hidden = append(hidden, hs)
	return hidden, r.rmsNorm(hs, d, encPrefix+"final_norm.weight"), valid
}

// program builds a model's program and loads it on the CPU interpreter.
func program(t *testing.T, build func(b *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error)) (*milcpu.Program, []mlpackage.Feature, []mlpackage.Feature) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "weight.bin")
	blobs, err := mlpackage.NewBlobWriter(path)
	if err != nil {
		t.Fatal(err)
	}
	b := mlpackage.NewBuilder("CoreML8", blobs)
	ins, outs, err := build(b)
	if err != nil {
		t.Fatal(err)
	}
	vars := make([]*mlpackage.Var, len(outs))
	for i, o := range outs {
		vars[i] = &mlpackage.Var{Name: o.Name}
	}
	prog := b.Finish(vars...)
	if err := blobs.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	p, err := milcpu.Load(prog, f)
	if err != nil {
		t.Fatal(err)
	}
	return p, ins, outs
}

func run(t *testing.T, m llm.Model, w llm.Weights, opts llm.Options, inputs map[string][]float32) []float32 {
	t.Helper()
	p, ins, outs := program(t, func(b *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error) {
		ins, out, err := m.Build(b, w, opts)
		return ins, []mlpackage.Feature{out}, err
	})
	feed := map[string]milcpu.Tensor{}
	for _, in := range ins {
		v, ok := inputs[in.Name]
		if !ok {
			t.Fatalf("no value for input %s", in.Name)
		}
		feed[in.Name] = milcpu.Tensor{Shape: in.Shape, Data: v}
	}
	res, err := p.Run(feed, milcpu.Options{})
	if err != nil {
		t.Fatal(err)
	}
	return res[outs[0].Name].Data
}

func relErr(got []float32, ref []float64) float64 {
	var se, sr float64
	for i := range ref {
		d := float64(got[i]) - ref[i]
		se += d * d
		sr += ref[i] * ref[i]
	}
	return math.Sqrt(se / sr)
}

// relErrRows is relErr over the first rows rows of width each.
func relErrRows(got []float32, ref []float64, rows, width int) float64 {
	return relErr(got[:rows*width], ref[:rows*width])
}

func f32(x []float64) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(v)
	}
	return out
}

func ones(n, valid int) []float32 {
	v := make([]float32, n)
	for i := range valid {
		v[i] = 1
	}
	return v
}

func randomMel(c *Config, seed uint64) []float64 {
	rng := rand.New(rand.NewPCG(seed, 1))
	mel := make([]float64, frames*c.Enc.MelBins)
	for i := range mel {
		mel[i] = r16(rng.Float64()*2 - 1)
	}
	return mel
}

var params = map[string]string{"audio-frames": fmt.Sprint(frames)}

// The encoder computes CohereAsrV2Encoder's last hidden state of a clip shorter than the
// program's frames (the subsampler's stages, the attention's keys and the convolution module
// masked after it), with norm-scale and without; one block at a time gives each block's output,
// and what follows the last block (Start = Layers) the final norm. Only the clip's positions are
// compared: those after it are padding.
func TestEncoderAgainstReference(t *testing.T) {
	for _, scale := range []string{"1", "16", "max"} {
		t.Run("norm-scale "+scale, func(t *testing.T) {
			c := tinyConfig(t, "")
			e := &Encoder{c}
			w := newWeights(c)
			mel := randomMel(c, 1)
			hidden, want, valid := encoderRef(t, c, w, mel, clip)
			n, d := Tokens(frames), c.Enc.HiddenSize
			if valid != 4 || n != 5 {
				t.Fatalf("%d positions of the clip of %d", valid, n)
			}
			opts := llm.Options{Format: "fp16", Params: map[string]string{"audio-frames": params["audio-frames"], "norm-scale": scale}}
			x := make([]float32, len(mel))
			copy(x, f32(mel[:clip*c.Enc.MelBins]))
			in := map[string][]float32{"x": x, "mask": ones(frames, clip), "pmask": ones(n, valid)}
			got := run(t, e, w, opts, in)
			if err := relErrRows(got, want, valid, d); err > 1e-4 {
				t.Errorf("relative error %g against the reference", err)
			}
			first := opts
			first.Layers, first.NoHead = 1, true
			if err := relErrRows(run(t, e, w, first, in), hidden[1], valid, d); err > 1e-4 {
				t.Errorf("the subsampler and block 0: relative error %g", err)
			}
			for i := 1; i < c.Enc.NumLayers; i++ {
				o := opts
				o.Start, o.Layers, o.NoHead = i, 1, true
				out := run(t, e, w, o, map[string][]float32{"x": f32(hidden[i]), "pmask": ones(n, valid)})
				if err := relErrRows(out, hidden[i+1], valid, d); err > 1e-4 {
					t.Errorf("block %d alone: relative error %g", i, err)
				}
			}
			head := opts
			head.Start = c.Enc.NumLayers
			out := run(t, e, w, head, map[string][]float32{"x": f32(hidden[c.Enc.NumLayers]), "pmask": ones(n, valid)})
			if err := relErrRows(out, want, valid, d); err > 1e-4 {
				t.Errorf("after the last block: relative error %g", err)
			}
		})
	}
}

// crossRef is the cross program's keys (after k_norm) and values of each decoder layer from the
// encoder's output enc (rows of the encoder's width), (positions, heads x hd) each.
func crossRef(t *testing.T, c *Config, w llm.Weights, enc []float64) (k, v [][]float64) {
	r := ref{t, w, c.Dec.RMSNormEps}
	dc := c.Dec
	proj := r.linear(enc, projector[:len(projector)-len(".weight")], c.Enc.HiddenSize, dc.HiddenSize, false)
	for i := 0; i < dc.NumLayers; i++ {
		p := decLayer(i) + "cross_attention."
		k = append(k, r.headNorm(r.linear(proj, p+"k_proj", dc.HiddenSize, dc.HiddenSize, false), dc.HeadDim, p+"k_norm.weight"))
		v = append(v, r.linear(proj, p+"v_proj", dc.HiddenSize, dc.HiddenSize, false))
	}
	return k, v
}

// heads lays rows of heads x hd out as (heads, rows, hd).
func headsFirst(x []float64, heads, hd int) []float64 {
	rows := len(x) / (heads * hd)
	out := make([]float64, len(x))
	for p := 0; p < rows; p++ {
		for h := 0; h < heads; h++ {
			copy(out[(h*rows+p)*hd:(h*rows+p+1)*hd], x[(p*heads+h)*hd:(p*heads+h+1)*hd])
		}
	}
	return out
}

func randomEncoding(c *Config, seed uint64) []float64 {
	rng := rand.New(rand.NewPCG(seed, 2))
	enc := make([]float64, Tokens(frames)*c.Enc.HiddenSize)
	for i := range enc {
		enc[i] = r16(rng.Float64()*2 - 1)
	}
	return enc
}

// The cross program gives each decoder layer's keys and values, laid out as the decoder takes
// them.
func TestCrossAgainstReference(t *testing.T) {
	c := tinyConfig(t, "")
	w := newWeights(c)
	enc := randomEncoding(c, 1)
	k, v := crossRef(t, c, w, enc)
	var want []float64
	for i := range k {
		want = append(want, headsFirst(k[i], c.Dec.NumHeads, c.Dec.HeadDim)...)
		want = append(want, headsFirst(v[i], c.Dec.NumHeads, c.Dec.HeadDim)...)
	}
	got := run(t, &Cross{c}, w, llm.Options{Format: "fp16", Params: params}, map[string][]float32{"x": f32(enc)})
	if err := relErr(got, want); err > 1e-4 {
		t.Errorf("relative error %g against the reference", err)
	}
}

var tokens = []int32{40, 7, 4, 5, 21, 9, 33, 12, 3, 17}

// decoderRef is CohereAsrV2Decoder's forward of tokens over the clip's cross keys and values
// (the first valid of the positions), returning the hidden state entering each layer (the
// token embeddings first, as the program's x) and the logits.
func decoderRef(t *testing.T, c *Config, w llm.Weights, ids []int32, k, v [][]float64, valid int) (hidden [][]float64, logits []float64) {
	dc := c.Dec
	r := ref{t, w, dc.RMSNormEps}
	d, hd, nh, nkv := dc.HiddenSize, dc.HeadDim, dc.NumHeads, dc.NumKVHeads
	emb := f16(t, w, embedTokens)
	s := len(ids)
	h := make([]float64, s*d)
	for i, id := range ids {
		copy(h[i*d:(i+1)*d], emb[int(id)*d:(int(id)+1)*d])
	}
	for i := 0; i < dc.NumLayers; i++ {
		hidden = append(hidden, h)
		l := decLayer(i)
		a := r.rmsNorm(h, d, l+"self_norm.weight")
		sa := l + "self_attention."
		q := rotate(r.headNorm(r.linear(a, sa+"q_proj", d, nh*hd, false), hd, sa+"q_norm.weight"), nh, hd, 0, dc.Rope.Theta)
		kk := rotate(r.headNorm(r.linear(a, sa+"k_proj", d, nkv*hd, false), hd, sa+"k_norm.weight"), nkv, hd, 0, dc.Rope.Theta)
		vv := r.linear(a, sa+"v_proj", d, nkv*hd, false)
		h = add(h, r.linear(attention(q, kk, vv, nh, nkv, hd, func(a, b int) bool { return b <= a }), sa+"o_proj", nh*hd, d, false), 1)
		a = r.rmsNorm(h, d, l+"cross_norm.weight")
		ca := l + "cross_attention."
		q = r.headNorm(r.linear(a, ca+"q_proj", d, nh*hd, false), hd, ca+"q_norm.weight")
		h = add(h, r.linear(attention(q, k[i], v[i], nh, nh, hd, func(a, b int) bool { return b < valid }), ca+"o_proj", nh*hd, d, false), 1)
		f := r.rmsNorm(h, d, l+"ffn_norm.weight")
		g := r.linear(f, l+"ffn.gate_proj", d, dc.IntermediateSize, false)
		u := r.linear(f, l+"ffn.up_proj", d, dc.IntermediateSize, false)
		for j := range g {
			g[j] = silu(g[j]) * u[j]
		}
		h = add(h, r.linear(g, l+"ffn.down_proj", dc.IntermediateSize, d, false), 1)
	}
	hidden = append(hidden, h)
	h = r.rmsNorm(h, d, decPrefix+"final_norm.weight")
	logits = make([]float64, s*dc.VocabSize)
	for i := 0; i < s; i++ {
		for o := 0; o < dc.VocabSize; o++ {
			var acc float64
			for j := 0; j < d; j++ {
				acc += h[i*d+j] * emb[o*d+j]
			}
			logits[i*dc.VocabSize+o] = acc
		}
	}
	return hidden, logits
}

// crossInputs is the decoder's xk_N, xv_N and xmask from the reference's keys and values.
func crossInputs(c *Config, k, v [][]float64, valid int) map[string][]float32 {
	in := map[string][]float32{"xmask": ones(Tokens(frames), valid)}
	for i := range k {
		in[fmt.Sprintf("xk_%d", i)] = f32(headsFirst(k[i], c.Dec.NumHeads, c.Dec.HeadDim))
		in[fmt.Sprintf("xv_%d", i)] = f32(headsFirst(v[i], c.Dec.NumHeads, c.Dec.HeadDim))
	}
	return in
}

func embed(t *testing.T, w llm.Weights, d *Decoder, ids []int32) []float32 {
	t.Helper()
	x, err := llm.Embed(w, d, ids)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range x {
		x[i] = float32(r16(float64(v))) // as the session writes it, and the reference reads the table
	}
	return x
}

// The decoder without a cache computes CohereAsrV2Decoder's logits over the clip's positions
// (xmask), with norm-scale and without; one layer at a time gives each layer's output, and what
// follows the last layer the logits.
func TestDecoderAgainstReference(t *testing.T) {
	for _, scale := range []string{"1", "16", "max"} {
		t.Run("norm-scale "+scale, func(t *testing.T) {
			c := tinyConfig(t, "")
			dec := &Decoder{c}
			w := newWeights(c)
			const valid = 4
			k, v := crossRef(t, c, w, randomEncoding(c, 3))
			hidden, want := decoderRef(t, c, w, tokens, k, v, valid)
			opts := llm.Options{Seq: len(tokens), Format: "fp16", Params: map[string]string{"audio-frames": params["audio-frames"], "norm-scale": scale}}
			in := crossInputs(c, k, v, valid)
			in["x"] = embed(t, w, dec, tokens)
			if err := relErr(run(t, dec, w, opts, in), want); err > 1e-4 {
				t.Errorf("relative error %g against the reference", err)
			}
			for i := 0; i < c.Dec.NumLayers; i++ {
				o := opts
				o.Start, o.Layers, o.NoHead = i, 1, true
				in["x"] = f32(hidden[i])
				if i == 0 {
					in["x"] = embed(t, w, dec, tokens)
				}
				if err := relErr(run(t, dec, w, o, in), hidden[i+1]); err > 1e-4 {
					t.Errorf("layer %d alone: relative error %g", i, err)
				}
			}
			head := opts
			head.Start = c.Dec.NumLayers
			in["x"] = f32(hidden[c.Dec.NumLayers])
			if err := relErr(run(t, dec, w, head, in), want); err > 1e-4 {
				t.Errorf("after the last layer: relative error %g", err)
			}
		})
	}
}

// Programs of 1 and 3 tokens per call with a KV cache, sharing one sequence in a decode.Session
// with the clip's keys, values and mask set once (SetInputF16), give the logits of the reference
// after every step, a padded step and a rewind to a mark among them.
func TestDecoderCached(t *testing.T) {
	c := tinyConfig(t, "")
	dec := &Decoder{c}
	w := newWeights(c)
	const valid = 4
	k, v := crossRef(t, c, w, randomEncoding(c, 4))
	_, want := decoderRef(t, c, w, tokens, k, v, valid)
	const cache = 16
	dir := t.TempDir()
	var paths []string
	for _, q := range []int{1, 3} {
		path, err := llm.Convert(Arch, dec, w, filepath.Join(dir, fmt.Sprintf("d-q%d.mlpackage", q)), "none", 0, llm.Options{Seq: q, Cache: cache, Format: "fp16", Params: params}, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		paths = append(paths, path)
	}
	s, cl, err := runner.OpenSession(context.Background(), nil, paths, dec)
	if err != nil {
		t.Fatal(err)
	}
	defer cl.Close()
	for name, val := range crossInputs(c, k, v, valid) {
		b := make([]byte, 2*len(val))
		bonsaiai.EncodeF16(b, val)
		if err := s.SetInputF16(name, b); err != nil {
			t.Fatal(err)
		}
	}
	vocab := c.Dec.VocabSize
	step := func(from, to int) []float32 {
		t.Helper()
		var rows [][]float32
		for i := from; i < to; i++ {
			row, err := llm.TokenRow(w, dec, tokens[i])
			if err != nil {
				t.Fatal(err)
			}
			rows = append(rows, row)
		}
		logits, err := s.Step(rows)
		if err != nil {
			t.Fatal(err)
		}
		return logits
	}
	worst := 0.0
	check := func(what string, logits []float32, pos int) {
		t.Helper()
		e := relErr(logits, want[(pos-1)*vocab:pos*vocab])
		worst = math.Max(worst, e)
		if e > 5e-3 {
			t.Errorf("%s: relative error %g after %d tokens", what, e, pos)
		}
	}
	check("1", step(0, 1), 1)
	check("2 padded", step(1, 3), 3)
	m := s.Mark()
	check("3", step(3, 6), 6)
	s.Rewind(m)
	check("rewound, 1", step(3, 4), 4)
	check("3 more", step(4, 7), 7)
	check("2 padded", step(7, 9), 9)
	t.Logf("worst relative error %.2g", worst)
}

func TestConfig(t *testing.T) {
	for _, edit := range []string{
		`"model_type": "cohere_asr_v2",→"model_type": "cohere_asr",`,
		`"CohereAsrV2ForConditionalGeneration"→"CohereAsrForConditionalGeneration"`,
		`"subsampling_factor": 8→"subsampling_factor": 4`,
		`"conv_kernel_size": 5→"conv_kernel_size": 4`,
		`"hidden_act": "silu", "attention_bias": false, "mlp_bias": true→"hidden_act": "gelu", "attention_bias": false, "mlp_bias": true`,
		`"attention_output_bias": true→"attention_output_bias": false`,
		`"feed_forward_residual_scale": 0.5→"feed_forward_residual_scale": 1.0`,
		`"qk_norm": true→"qk_norm": false`,
		`"num_key_value_heads": 2→"num_key_value_heads": 3`,
		`"head_dim": 8→"head_dim": 16`,
		`"max_position_embeddings": 64→"max_position_embeddings": 64, "sliding_window": 16`,
		`"rope_theta": 10000.0}, "attention_bias"→"rope_theta": 10000.0, "partial_rotary_factor": 0.5}, "attention_bias"`,
		`{"rope_type": "default", "rope_theta": 10000.0}, "convolution_bias"→{"rope_type": "linear", "rope_theta": 10000.0}, "convolution_bias"`,
		`"tie_word_embeddings": true→"tie_word_embeddings": false`,
		`"vocab_size": 48, "tie→"vocab_size": 64, "tie`,
	} {
		from, to, _ := strings.Cut(edit, "→")
		if !strings.Contains(tiny, from) {
			t.Fatalf("%q is not in the config", from)
		}
		if _, err := ParseConfig([]byte(strings.Replace(tiny, from, to, 1))); err == nil {
			t.Errorf("accepted %s", to)
		}
	}
	c := tinyConfig(t, "")
	b := mlpackage.NewBuilder("CoreML8", nil)
	w := newWeights(c)
	if _, _, err := (&Encoder{c}).Build(b, w, llm.Options{Cache: 8}); err == nil {
		t.Error("an encoder with a KV cache was built")
	}
	for _, p := range []map[string]string{{"audio-frames": "4"}, {"norm-scale": "3"}, {"norm-scale": "0.5"}, {"norm-scale": "min"}} {
		if _, _, err := (&Encoder{c}).Build(b, w, llm.Options{Params: p}); err == nil {
			t.Errorf("%v accepted", p)
		}
	}
	if got := fmt.Sprint(Tokens(3500), Tokens(2473), Tokens(8), Tokens(9)); got != "438 310 1 2" {
		t.Errorf("tokens %s", got)
	}
}
