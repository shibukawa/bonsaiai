package cohereasr

import (
	"fmt"
	"math"
	"strconv"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// EncoderArch registers the audio encoder with the whitelist; it is chosen with -arch on the
// checkpoint's config.json, whose model_type selects the decoder (Arch).
var EncoderArch = &llm.Arch{
	Name:  "cohere-asr-encoder",
	Title: "Cohere Transcribe audio encoder",
	Params: []llm.Param{
		{Name: "audio-frames", Default: "3500", Usage: "mel frames (10 ms each) of the encoder's program: the longest clip it takes (35 s, the feature extractor's max_audio_clip_s)"},
		{Name: "norm-scale", Default: "16", Usage: "Cohere Transcribe encoder: power of two each RMSNorm's input is divided by before its squares, which overflow fp16 past 256: the residual stream of cohere-transcribe-2.0-nano reaches 738 in its last blocks; 1 disables"},
	},
	Format:     "lut8",
	LoadConfig: func(raw []byte) (llm.Model, error) { return ParseEncoderConfig(raw) },
}

func init() { llm.Register(EncoderArch) }

// Encoder is the audio encoder of a Cohere Transcribe checkpoint (llm.Model).
type Encoder struct{ *Config }

// ParseEncoderConfig parses config.json for the audio encoder.
func ParseEncoderConfig(raw []byte) (*Encoder, error) {
	c, err := ParseConfig(raw)
	if err != nil {
		return nil, err
	}
	return &Encoder{c}, nil
}

// Hidden is the encoder's width, of the hidden state between layers. The input of a program that
// starts at the first layer is the mel frames instead.
func (e *Encoder) Hidden() int { return e.Enc.HiddenSize }

// Layers is the number of Conformer blocks.
func (e *Encoder) Layers() int { return e.Enc.NumLayers }

// Output is the encoder's last hidden state, after its final norm.
func (e *Encoder) Output() (int, bool) { return e.Enc.HiddenSize, false }

// Embedding is empty: the input is mel frames.
func (e *Encoder) Embedding() string { return "" }

// Tensors lists the tensors the encoder reads. Unused: conv.batch_norm.num_batches_tracked
// (training's), preprocessor.featurizer (the feature extractor's window and mel filters, which
// Features computes), aux_ctc (the word timestamp heads, not converted) and the decoder's, which
// the cross program and the decoder read.
func (e *Encoder) Tensors() map[string][]int {
	c := e.Enc
	d, f, ch := c.HiddenSize, c.IntermediateSize, c.SubChannels
	t := map[string][]int{
		encPrefix + "pre_encode.conv.0.weight": {ch, 1, 3, 3},
		encPrefix + "pre_encode.conv.0.bias":   {ch},
		encPrefix + "pre_encode.out.weight":    {d, ch * c.MelBins / 8},
		encPrefix + "pre_encode.out.bias":      {d},
		encPrefix + "final_norm.weight":        {d},
	}
	for _, i := range []int{2, 5} {
		t[fmt.Sprintf("%spre_encode.conv.%d.weight", encPrefix, i)] = []int{ch, 1, 3, 3}
		t[fmt.Sprintf("%spre_encode.conv.%d.bias", encPrefix, i)] = []int{ch}
		t[fmt.Sprintf("%spre_encode.conv.%d.weight", encPrefix, i+1)] = []int{ch, ch, 1, 1}
		t[fmt.Sprintf("%spre_encode.conv.%d.bias", encPrefix, i+1)] = []int{ch}
	}
	hd := c.HeadDim
	for i := 0; i < c.NumLayers; i++ {
		p := encLayer(i)
		for _, n := range []string{"norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"} {
			t[p+n+".weight"] = []int{d}
		}
		for _, ff := range []string{"feed_forward1.", "feed_forward2."} {
			t[p+ff+"gate_proj.weight"] = []int{f, d}
			t[p+ff+"up_proj.weight"] = []int{f, d}
			t[p+ff+"down_proj.weight"] = []int{d, f}
			if c.MLPBias {
				t[p+ff+"gate_proj.bias"] = []int{f}
				t[p+ff+"up_proj.bias"] = []int{f}
				t[p+ff+"down_proj.bias"] = []int{d}
			}
		}
		a := p + "self_attn."
		for _, n := range []string{"linear_q", "linear_k", "linear_v"} {
			t[a+n+".weight"] = []int{c.NumHeads * hd, d}
			if c.AttentionBias {
				t[a+n+".bias"] = []int{c.NumHeads * hd}
			}
		}
		t[a+"linear_out.weight"] = []int{d, c.NumHeads * hd}
		t[a+"linear_out.bias"] = []int{d}
		t[a+"q_norm.weight"] = []int{hd}
		t[a+"k_norm.weight"] = []int{hd}
		cv := p + "conv."
		t[cv+"pointwise_conv1.weight"] = []int{2 * d, d, 1}
		t[cv+"depthwise_conv.weight"] = []int{d, 1, c.ConvKernel}
		t[cv+"pointwise_conv2.weight"] = []int{d, d, 1}
		if c.ConvolutionBias {
			t[cv+"pointwise_conv1.bias"] = []int{2 * d}
			t[cv+"depthwise_conv.bias"] = []int{d}
			t[cv+"pointwise_conv2.bias"] = []int{d}
		}
		for _, n := range []string{"weight", "bias", "running_mean", "running_var"} {
			t[cv+"batch_norm."+n] = []int{d}
		}
	}
	return t
}

// Frames parses the frames parameter: the mel frames of the encoder's program.
func Frames(param string) (int, error) {
	n, err := strconv.Atoi(param)
	if err != nil || n < 8 {
		return 0, fmt.Errorf("cohereasr: audio-frames %q is not a number of mel frames (8 or more)", param)
	}
	return n, nil
}

// NormScale parses the norm-scale parameter: a power of two of 1 or more.
func NormScale(param string) (float64, error) {
	s, err := strconv.ParseFloat(param, 64)
	if err != nil || s < 1 || math.Exp2(math.Round(math.Log2(s))) != s {
		return 0, fmt.Errorf("cohereasr: norm-scale %q is not a power of two of 1 or more", param)
	}
	return s, nil
}

type encoder struct {
	*blocks.Graph
	cfg       *EncoderConfig
	normScale float64
	n         int // positions
	d         int
	cos, sin  *mlpackage.Var
	bias      *mlpackage.Var // the attention's additive mask over the positions
	pmask     *mlpackage.Var // (1, n, 1): 1 for the clip's positions, 0 after them
}

// Build writes the encoder for clips of up to the audio-frames of opts.Params; opts.Seq is not used.
// When the program starts at the first layer its inputs are x, the clip's log mel frames (1,
// frames, mel bins) as Features computes them (zero after the clip), and mask (1, frames), 1 for
// the clip's frames and 0 after them; otherwise x is the hidden state (1, Tokens(frames),
// hidden). Every program also takes pmask (1, Tokens(frames)), 1 for the clip's positions
// (Tokens of its frames) and 0 after them, which masks the attention's keys and the convolution
// module's input, as transformers does for a batch padded after the clip. The output y is the
// last hidden state (1, Tokens(frames), hidden), after the final norm, or the hidden state after
// the last built layer of a truncated program (and with NoHead).
func (e *Encoder) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	frames, err := Frames(EncoderArch.Param(opts, "audio-frames"))
	if err != nil {
		return nil, out, err
	}
	if opts.Cache > 0 {
		return nil, out, fmt.Errorf("cohereasr: the audio encoder has no KV cache")
	}
	if opts.Group == 0 {
		opts.Group = 16
	}
	if opts.Format == "" {
		opts.Format = EncoderArch.Format
	}
	c := &e.Enc
	nl := c.NumLayers
	if opts.Layers <= 0 || opts.Start+opts.Layers > nl {
		opts.Layers = nl - opts.Start
	}
	normScale, err := NormScale(EncoderArch.Param(opts, "norm-scale"))
	if err != nil {
		return nil, out, err
	}
	m := &encoder{Graph: &blocks.Graph{Name: "cohereasr", B: b, W: w, Opts: opts}, cfg: c, n: Tokens(frames), d: c.HiddenSize, normScale: normScale}
	err = blocks.Run(func() {
		var h *mlpackage.Var
		input := func(name string, shape ...int) *mlpackage.Var {
			v := b.Input(name, mlpackage.Float16, shape...)
			ins = append(ins, mlpackage.Feature{Name: name, DType: mlpackage.Float16, Shape: shape})
			return v
		}
		if opts.Start == 0 {
			x := input("x", 1, frames, c.MelBins)
			mask := input("mask", 1, frames)
			h = m.subsample(x, mask)
		} else {
			h = input("x", 1, m.n, m.d)
		}
		pm := input("pmask", 1, m.n)
		m.pmask = m.Op("reshape", map[string]any{"x": pm, "shape": m.B.Ints(1, int32(m.n), 1)}, 1, m.n, 1)
		m.bias = m.MaskBias(pm)
		for i := opts.Start; i < opts.Start+opts.Layers; i++ {
			h = m.layer(i, h)
		}
		if opts.Start+opts.Layers == nl && !opts.NoHead {
			h = m.norm(h, encPrefix+"final_norm.weight", m.d)
		}
		y := b.NamedOp("identity", "y", map[string]any{"x": h}, mlpackage.Float16, h.Shape...)
		out = mlpackage.Feature{Name: y.Name, DType: mlpackage.Float16, Shape: y.Shape}
	})
	return ins, out, err
}

// norm is CohereAsrV2RMSNorm of the residual stream over the last axis (n wide), its input divided by norm-scale before
// the squares (blocks.RMSNormScaled). Its eps (2^-32) is under fp16's smallest subnormal and adds
// nothing in fp16.
func (m *encoder) norm(x *mlpackage.Var, name string, n int) *mlpackage.Var {
	return m.RMSNormScaled(x, name, m.Get(name, n), m.cfg.RMSNormEps, m.normScale)
}

// strided is a stride 2 Conv2d with a 3x3 kernel and padding 1 over (time, mel) of x (1, T, F,
// C) laid out channels last, as nine taps: the kernel (out channels, 1, 3, 3) is indexed
// [channel][time][mel] (the input is (batch, 1, time, mel)). A depthwise convolution takes
// channel c from channel c of x; the first, of one input channel, broadcasts it.
func (m *encoder) strided(x *mlpackage.Var, name string, ch int) *mlpackage.Var {
	t, f := x.Shape[1], x.Shape[2]
	t2, f2 := (t+1)/2, (f+1)/2
	padded := m.Op("pad", map[string]any{"x": x, "pad": m.B.Ints(1, 1, 1, 1, 0, 0), "mode": m.Str("constant"), "constant_val": m.B.ScalarF16(0)}, 1, t+2, f+2, x.Shape[3])
	w := m.Get(name+".weight", ch, 1, 3, 3)
	var y *mlpackage.Var
	for kt := 0; kt < 3; kt++ {
		for kf := 0; kf < 3; kf++ {
			tap := make([]float32, ch)
			for c := range tap {
				tap[c] = w[c*9+kt*3+kf]
			}
			wv := m.F16s(fmt.Sprintf("%s.weight.tap%d%d", name, kt, kf), []int{1, 1, 1, ch}, tap)
			seg := m.Op("slice_by_index", map[string]any{"x": padded, "begin": m.B.Ints(0, int32(kt), int32(kf), 0),
				"end": m.B.Ints(1, int32(kt+2*t2-1), int32(kf+2*f2-1), int32(x.Shape[3])), "stride": m.B.Ints(1, 2, 2, 1),
				"begin_mask": m.Bools(true, false, false, true), "end_mask": m.Bools(true, false, false, true)}, 1, t2, f2, x.Shape[3])
			term := m.Op("mul", map[string]any{"x": seg, "y": wv}, 1, t2, f2, ch)
			if y == nil {
				y = term
			} else {
				y = m.Op("add", map[string]any{"x": y, "y": term}, 1, t2, f2, ch)
			}
		}
	}
	bias := m.F16s(name+".bias", []int{1, 1, 1, ch}, m.Get(name+".bias", ch))
	return m.Op("add", map[string]any{"x": y, "y": bias}, 1, t2, f2, ch)
}

// pointwise is a 1x1 Conv2d over the channels (the last axis) with its bias.
func (m *encoder) pointwise(x *mlpackage.Var, name string, ch int) *mlpackage.Var {
	w := m.Matrix(name+".weight", m.Get(name+".weight", ch, ch, 1, 1), ch, ch)
	bias := m.F16s(name+".bias", []int{ch}, m.Get(name+".bias", ch))
	return m.Op("linear", map[string]any{"x": x, "weight": w, "bias": bias}, x.Shape...)
}

// halve keeps every other position of a validity mask (1, T, 1, 1): a stride 2 output t exists
// for the clip when the input at 2t does (transformers' output length (L - 1) // 2 + 1).
func (m *encoder) halve(mask *mlpackage.Var) *mlpackage.Var {
	t := mask.Shape[1]
	return m.Op("slice_by_index", map[string]any{"x": mask, "begin": m.B.Ints(0, 0, 0, 0), "end": m.B.Ints(1, int32(t), 1, 1), "stride": m.B.Ints(1, 2, 1, 1),
		"begin_mask": m.Bools(true, true, true, true), "end_mask": m.Bools(true, true, true, true)}, 1, (t+1)/2, 1, 1)
}

// subsample is CohereAsrV2EncoderSubsamplingConv2D: the frames after the clip are zero, as is
// each stage's output past the clip (transformers multiplies every convolution's output by the
// stage's mask; SiLU keeps a zero), then the channels and the remaining mel bins are flattened,
// channel major, and projected to the encoder's width.
func (m *encoder) subsample(x, mask *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	ch, p := c.SubChannels, encPrefix+"pre_encode."
	t := x.Shape[1]
	h := m.Op("reshape", map[string]any{"x": x, "shape": m.B.Ints(1, int32(t), int32(c.MelBins), 1)}, 1, t, c.MelBins, 1)
	mk := m.Op("reshape", map[string]any{"x": mask, "shape": m.B.Ints(1, int32(t), 1, 1)}, 1, t, 1, 1)
	h = m.Op("mul", map[string]any{"x": h, "y": mk}, h.Shape...)
	gate := func(v *mlpackage.Var) *mlpackage.Var {
		mk = m.halve(mk)
		return m.Op("mul", map[string]any{"x": v, "y": mk}, v.Shape...)
	}
	conv := func(i int) string { return fmt.Sprintf("%sconv.%d", p, i) }
	h = gate(m.SiLU(m.strided(h, conv(0), ch)))
	h = gate(m.SiLU(m.pointwise(m.strided(h, conv(2), ch), conv(3), ch)))
	h = gate(m.SiLU(m.pointwise(m.strided(h, conv(5), ch), conv(6), ch)))
	// (1, T/8, F/8, C) -> (1, T/8, C * F/8), channel major as transformers flattens it
	n, f := h.Shape[1], h.Shape[2]
	h = m.Op("transpose", map[string]any{"x": h, "perm": m.B.Ints(0, 1, 3, 2)}, 1, n, ch, f)
	h = m.Op("reshape", map[string]any{"x": h, "shape": m.B.Ints(1, int32(n), int32(ch*f))}, 1, n, ch*f)
	return m.LinearBias(h, p+"out.weight", p+"out.bias", "", m.d)
}

// layer is CohereAsrV2EncoderBlock: a macaron Conformer block of pre norms, the feed forwards'
// residuals halved.
func (m *encoder) layer(i int, h *mlpackage.Var) *mlpackage.Var {
	p, d := encLayer(i), m.d
	add := func(x, y *mlpackage.Var) *mlpackage.Var {
		return m.Op("add", map[string]any{"x": x, "y": y}, x.Shape...)
	}
	half := func(x *mlpackage.Var) *mlpackage.Var {
		return m.Op("mul", map[string]any{"x": x, "y": m.B.ScalarF16(0.5)}, x.Shape...)
	}
	h = add(h, half(m.feedForward(p+"feed_forward1.", m.norm(h, p+"norm_feed_forward1.weight", d))))
	h = add(h, m.attention(p+"self_attn.", m.norm(h, p+"norm_self_att.weight", d)))
	h = add(h, m.convModule(p+"conv.", m.norm(h, p+"norm_conv.weight", d)))
	return add(h, half(m.feedForward(p+"feed_forward2.", m.norm(h, p+"norm_feed_forward2.weight", d))))
}

// feedForward is CohereAsrV2EncoderFeedForward: down(silu(gate(x)) * up(x)), with biases when
// mlp_bias is set.
func (m *encoder) feedForward(p string, x *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	g := m.SiLU(linear(m.Graph, x, p+"gate_proj", c.MLPBias, c.IntermediateSize))
	u := linear(m.Graph, x, p+"up_proj", c.MLPBias, c.IntermediateSize)
	gu := m.Op("mul", map[string]any{"x": g, "y": u}, g.Shape...)
	return linear(m.Graph, gu, p+"down_proj", c.MLPBias, m.d)
}

// attention is CohereAsrV2EncoderAttention: bidirectional attention over the clip's positions
// (pmask), the queries and keys RMS normalized per head before RoPE.
func (m *encoder) attention(p string, x *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	nh, hd := c.NumHeads, c.HeadDim
	if m.cos == nil {
		m.cos, m.sin = m.RopeTables("enc", blocks.DefaultRopeInvFreq(c.Rope.Theta, hd), m.n, hd)
	}
	proj := func(name, norm string) *mlpackage.Var {
		t := m.SplitHeads(linear(m.Graph, x, p+name, c.AttentionBias, nh*hd), nh, hd)
		if norm != "" {
			// the projections are small (|q| under 0.5 in cohere-transcribe-2.0-nano): their squares
			// are taken as they are, which norm-scale would push under fp16's subnormals
			t = m.ApplyRope(m.RMSNorm(t, p+norm+".weight", hd, c.RMSNormEps, 1), m.cos, m.sin)
		}
		return m.ToHeads(t)
	}
	q, k, v := proj("linear_q", "q_norm"), proj("linear_k", "k_norm"), proj("linear_v", "")
	o := m.SDPA(q, k, v, func() *mlpackage.Var { return m.bias })
	return m.LinearBias(m.FromHeads(o), p+"linear_out.weight", p+"linear_out.bias", "", m.d)
}

// convModule is CohereAsrV2EncoderConvolutionModule: pointwise_conv1 and a GLU over the
// channels, the positions after the clip set to zero, the depthwise convolution (padded with
// zeros) with the batch norm's running statistics folded into it, SiLU and pointwise_conv2.
func (m *encoder) convModule(p string, x *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	d, n, k := m.d, m.n, c.ConvKernel
	pw1 := m.Get(p+"pointwise_conv1.weight", 2*d, d, 1)
	half := func(j int, name string) *mlpackage.Var {
		v := m.Op("linear", map[string]any{"x": x, "weight": m.Matrix(fmt.Sprintf("%spointwise_conv1.weight.%s", p, name), pw1[j*d*d:(j+1)*d*d], d, d)}, 1, n, d)
		if c.ConvolutionBias {
			bias := m.Get(p+"pointwise_conv1.bias", 2*d)[j*d : (j+1)*d]
			v = m.Op("add", map[string]any{"x": v, "y": m.F16s(fmt.Sprintf("%spointwise_conv1.bias.%s", p, name), []int{d}, bias)}, 1, n, d)
		}
		return v
	}
	h := m.Op("mul", map[string]any{"x": half(0, "value"), "y": m.Sigmoid(half(1, "gate"))}, 1, n, d)
	h = m.Op("mul", map[string]any{"x": h, "y": m.pmask}, 1, n, d)

	// batch norm (eval): (conv(h) - mean) / sqrt(var + eps) * weight + bias, folded into the
	// convolution's taps and bias
	dw := m.Get(p+"depthwise_conv.weight", d, 1, k)
	bnW, bnB := m.Get(p+"batch_norm.weight", d), m.Get(p+"batch_norm.bias", d)
	mean, variance := m.Get(p+"batch_norm.running_mean", d), m.Get(p+"batch_norm.running_var", d)
	var convBias []float32
	if c.ConvolutionBias {
		convBias = m.Get(p+"depthwise_conv.bias", d)
	}
	scale := make([]float64, d)
	bias := make([]float32, d)
	for ch := range d {
		scale[ch] = float64(bnW[ch]) / math.Sqrt(float64(variance[ch])+batchNormEps)
		b := -float64(mean[ch])
		if convBias != nil {
			b += float64(convBias[ch])
		}
		bias[ch] = float32(b*scale[ch] + float64(bnB[ch]))
	}
	pad := (k - 1) / 2
	padded := m.Op("pad", map[string]any{"x": h, "pad": m.B.Ints(0, 0, int32(pad), int32(pad), 0, 0), "mode": m.Str("constant"), "constant_val": m.B.ScalarF16(0)}, 1, n+k-1, d)
	var y *mlpackage.Var
	for j := 0; j < k; j++ {
		tap := make([]float32, d)
		for ch := range tap {
			tap[ch] = float32(float64(dw[ch*k+j]) * scale[ch])
		}
		wv := m.F16s(fmt.Sprintf("%sdepthwise_conv.weight.tap%d", p, j), []int{1, 1, d}, tap)
		seg := m.Op("slice_by_index", map[string]any{"x": padded, "begin": m.B.Ints(0, int32(j), 0), "end": m.B.Ints(1, int32(j+n), int32(d)),
			"begin_mask": m.Bools(true, false, true), "end_mask": m.Bools(true, false, true)}, 1, n, d)
		term := m.Op("mul", map[string]any{"x": seg, "y": wv}, 1, n, d)
		if y == nil {
			y = term
		} else {
			y = m.Op("add", map[string]any{"x": y, "y": term}, 1, n, d)
		}
	}
	y = m.Op("add", map[string]any{"x": y, "y": m.F16s(p+"depthwise_conv.bias.folded", []int{1, 1, d}, bias)}, 1, n, d)
	y = m.SiLU(y)
	pw2 := m.Matrix(p+"pointwise_conv2.weight", m.Get(p+"pointwise_conv2.weight", d, d, 1), d, d)
	y = m.Op("linear", map[string]any{"x": y, "weight": pw2}, 1, n, d)
	if c.ConvolutionBias {
		y = m.Op("add", map[string]any{"x": y, "y": m.F16s(p+"pointwise_conv2.bias", []int{d}, m.Get(p+"pointwise_conv2.bias", d))}, 1, n, d)
	}
	return y
}
