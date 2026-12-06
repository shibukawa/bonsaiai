//go:build arm64

package qnnlower_test

import (
	"cmp"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// TestAudioOps: the operations of the audio models' convolutional programs (Magenta's
// SpectroStream decoder and encoder, MOSS-SoundEffect's DAC) give the CPU interpreter's values on
// the HTP: a convolution over a batch of 2, elu (large negative inputs among its values), a
// transposed convolution of stride (2, 1) with and without an output padding, and clip.
func TestAudioOps(t *testing.T) {
	b := backend(t)
	rng := rand.New(rand.NewPCG(3, 4))
	vals := func(n int, s float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * s
		}
		return v
	}
	const N, C, H, W, Co = 2, 16, 11, 5, 8
	for _, outPad := range []int{0, 1} {
		t.Run(fmt.Sprint("outpad", outPad), func(t *testing.T) {
			oh, ow := (H-1)*2+4-2+outPad, (W-1)+3-2
			part := &milpart.Part{Name: "audio", Model: "test", Body: func(g *milpart.Graph) {
				x := g.Input("x", N, C, H, W)
				h := g.Op("conv", map[string]any{ // milpart's Conv2D declares a batch of 1
					"x": x, "weight": g.F16s("c1.k", []int{C, C, 3, 3}, vals(C*C*9, 0.3)), "bias": g.F16s("c1.b", []int{C}, vals(C, 0.1)),
					"strides": g.B.Ints(1, 1), "pad_type": g.Str("custom"), "pad": g.B.Ints(1, 1, 1, 1),
					"dilations": g.B.Ints(1, 1), "groups": g.B.ScalarI32(1),
				}, N, C, H, W)
				h = g.Op("elu", map[string]any{"x": h, "alpha": g.B.ScalarF16(1)}, h.Shape...)
				h = g.Op("conv_transpose", map[string]any{
					"x": h, "weight": g.F16s("ct.k", []int{C, Co, 4, 3}, vals(C*Co*12, 0.3)), "bias": g.F16s("ct.b", []int{Co}, vals(Co, 0.1)),
					"strides": g.B.Ints(2, 1), "pad_type": g.Str("custom"), "pad": g.B.Ints(1, 1, 1, 1),
					"dilations": g.B.Ints(1, 1), "groups": g.B.ScalarI32(1), "output_shape": g.B.Ints(N, Co, int32(oh), int32(ow)),
				}, N, Co, oh, ow)
				h = g.Op("clip", map[string]any{"x": h, "alpha": g.B.ScalarF16(-0.5), "beta": g.B.ScalarF16(0.75)}, h.Shape...)
				g.Output(h)
			}}
			path := filepath.Join(t.TempDir(), "audio.mlpackage")
			if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
				t.Fatal(err)
			}
			m, err := qnnlower.OpenPackage(b, path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			x := vals(N*C*H*W, 3)
			x[0], x[1] = -2e4, -500 // elu's exp of a large negative value (the HTP's NaN past about -1e4)
			in := map[string][]float32{"x": x}
			got := runHTP(t, m, in)
			want := runCPU(t, path, in)
			e := relErr(got, want)
			t.Logf("ops %v, relative error %.3g", m.Program.Ops, e)
			if e > 5e-3 {
				t.Errorf("relative error %.3g", e)
			}
		})
	}
}

// TestSpeechOps: the operations of Supertonic's programs give the CPU interpreter's values on the
// HTP: a 1 D convolution over a batch of 2 (dilated, and one of groups as its channels), the
// sequence padded with its edge frames (pad's replicate), erf (as the exact GELU writes it) and
// softplus.
func TestSpeechOps(t *testing.T) {
	b := backend(t)
	rng := rand.New(rand.NewPCG(5, 6))
	vals := func(n int, s float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * s
		}
		return v
	}
	const N, C, T, K = 2, 16, 24, 5
	for _, out := range []string{"pad", "conv", "erf", "softplus"} {
		t.Run(out, func(t *testing.T) {
			part := &milpart.Part{Name: "speech", Model: "test", Body: func(g *milpart.Graph) {
				x := g.Input("x", N, C, T)
				h := g.Op("pad", map[string]any{"x": x, "pad": g.B.Ints(0, 0, 0, 0, 2*(K/2), 2*(K/2)), "mode": g.Str("replicate"), "constant_val": g.B.ScalarF16(0)}, N, C, T+4*(K/2))
				if out == "pad" {
					g.Output(h)
					return
				}
				h = g.Op("conv", map[string]any{
					"x": h, "weight": g.F16s("dw.k", []int{C, 1, K}, vals(C*K, 0.5)), "bias": g.F16s("dw.b", []int{C}, vals(C, 0.1)),
					"strides": g.B.Ints(1), "pad_type": g.Str("valid"), "dilations": g.B.Ints(2), "groups": g.B.ScalarI32(C),
				}, N, C, T)
				h = g.Op("conv", map[string]any{
					"x": h, "weight": g.F16s("pw.k", []int{2 * C, C, 3}, vals(2*C*C*3, 0.3)), "bias": g.F16s("pw.b", []int{2 * C}, vals(2*C, 0.1)),
					"strides": g.B.Ints(1), "pad_type": g.Str("custom"), "pad": g.B.Ints(1, 1), "dilations": g.B.Ints(1), "groups": g.B.ScalarI32(1),
				}, N, 2*C, T)
				if out != "conv" {
					h = g.Op(out, map[string]any{"x": h}, h.Shape...)
				}
				g.Output(h)
			}}
			path := filepath.Join(t.TempDir(), "speech.mlpackage")
			if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
				t.Fatal(err)
			}
			m, err := qnnlower.OpenPackage(b, path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			in := map[string][]float32{"x": vals(N*C*T, 3)}
			got := runHTP(t, m, in)
			want := runCPU(t, path, in)
			e := relErr(got, want)
			t.Logf("ops %v, relative error %.3g", m.Program.Ops, e)
			if e > 5e-3 {
				t.Errorf("relative error %.3g", e)
			}
		})
	}
}

// TestSoftmaxShapes: Supertonic's style attention (2 batches of 2 heads, 32 queries over 50
// constant keys, a set of keys a batch, the queries joined from a linear's halves or not): a
// matmul with a constant of more than one batch was 32 % off on the HTP before it was split by
// batch; against the CPU interpreter.
func TestSoftmaxShapes(t *testing.T) {
	b := backend(t)
	rng := rand.New(rand.NewPCG(9, 10))
	vals := func(n int, s float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * s
		}
		return v
	}
	for _, c := range []struct {
		sh     []int
		joined bool
	}{{[]int{2, 2, 32, 50}, false}, {[]int{2, 2, 32, 50}, true}, {[]int{1, 2, 32, 50}, false}, {[]int{2, 2, 32, 64}, true}} {
		sh := c.sh
		t.Run(fmt.Sprint(sh, c.joined), func(t *testing.T) {
			part := &milpart.Part{Name: "softmax", Model: "test", Body: func(g *milpart.Graph) {
				var q *mlpackage.Var
				if c.joined {
					// as Supertonic's: two halves of a linear's output, each (1, heads, rows, 128), joined
					x := g.Input("x", sh[0], sh[2], sh[1]*128)
					var hs []*mlpackage.Var
					for h := range sh[1] {
						hs = append(hs, g.Reshape(g.Slice(x, 2, h*128, (h+1)*128), 1, sh[0], sh[2], 128))
					}
					q = g.Concat(0, hs...)
				} else {
					q = g.Input("x", sh[0], sh[1], sh[2], 128)
				}
				// the keys a constant of each batch, (batch, heads, 128, keys), not transposed
				k := g.F16s("k", []int{sh[0], sh[1], 128, sh[3]}, vals(sh[0]*sh[1]*sh[3]*128, 1))
				s := g.MatMul(q, k, false, false)
				s = g.Op("real_div", map[string]any{"x": s, "y": g.B.ScalarF16(float32(math.Sqrt(128)))}, s.Shape...)
				g.Output(g.Op("softmax", map[string]any{"x": s, "axis": g.B.ScalarI32(-1)}, sh...))
			}}
			path := filepath.Join(t.TempDir(), "softmax.mlpackage")
			if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
				t.Fatal(err)
			}
			m, err := qnnlower.OpenPackage(b, path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			in := map[string][]float32{"x": vals(sh[0]*sh[1]*sh[2]*128, 1)} // either form holds as many
			got := runHTP(t, m, in)
			want := runCPU(t, path, in)
			e := relErr(got, want)
			t.Logf("ops %v, relative error %.3g", m.Program.Ops, e)
			if e > 5e-3 {
				t.Errorf("relative error %.3g", e)
			}
		})
	}
}

// TestBatchedConstMatMul: which matmuls of a constant y of more than one batch the HTP gets
// wrong as one MatMul (KeepBatchedConst: only Supertonic's style keys (2, 2, 128, 50), of two
// batches and two heads, relative error 1; its (2, 1, 128, 50) and the TTS depthformer's codebook
// heads (12, 1024, 2017) are right), and that each is right as the lowering leaves or splits it.
func TestBatchedConstMatMul(t *testing.T) {
	b := backend(t)
	rng := rand.New(rand.NewPCG(11, 12))
	vals := func(n int, s float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * s
		}
		return v
	}
	for _, c := range []struct{ x, y []int }{
		{[]int{2, 2, 32, 128}, []int{2, 2, 128, 50}},
		{[]int{2, 1, 32, 128}, []int{2, 1, 128, 50}},
		{[]int{12, 1, 1024}, []int{12, 1024, 2017}},
	} {
		for _, keep := range []bool{true, false} {
			t.Run(fmt.Sprint(c.y, keep), func(t *testing.T) {
				qnnlower.KeepBatchedConst(keep)
				defer qnnlower.KeepBatchedConst(false)
				part := &milpart.Part{Name: "bmm", Model: "test", Body: func(g *milpart.Graph) {
					x := g.Input("x", c.x...)
					y := g.F16s("w", c.y, vals(numel(c.y), 0.1))
					g.Output(g.Scale(g.MatMul(x, y, false, false), 1))
				}}
				path := filepath.Join(t.TempDir(), "bmm.mlpackage")
				if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
					t.Fatal(err)
				}
				m, err := qnnlower.OpenPackage(b, path)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				in := map[string][]float32{"x": vals(numel(c.x), 1)}
				e := relErr(runHTP(t, m, in), runCPU(t, path, in))
				t.Logf("as one MatMul %v: relative error %.3g", keep, e)
				if !keep && e > 5e-3 {
					t.Errorf("relative error %.3g", e)
				}
			})
		}
	}
}

// TestDiTAttentionForms times MOSS-SoundEffect's DiT self-attention (12 heads of 128 over 1500
// rows) on the HTP in a few forms: as one SDPA (the scale on the scores), the queries in chunks
// (QChunkAttention, as Anima's), and the scale folded into the queries.
func TestDiTAttentionForms(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_QNN_TIMING") == "" {
		t.Skip("BONSAIAI_TEST_QNN_TIMING not set")
	}
	b := backend(t)
	// BONSAIAI_TEST_QNN_ATTN_SHAPE=H,N,D (Whisper's encoder: 20,1500,64)
	H, N, D := 12, 1500, 128
	if v := os.Getenv("BONSAIAI_TEST_QNN_ATTN_SHAPE"); v != "" {
		fmt.Sscanf(v, "%d,%d,%d", &H, &N, &D)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	in := map[string][]float32{}
	for _, n := range []string{"q", "k", "v"} {
		x := make([]float32, H*N*D)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.3)
		}
		in[n] = x
	}
	sc := 1 / math.Sqrt(float64(D))
	var want []float32
	forms := []string{"sdpa", "qscaled", "chunk512", "chunk256", "chunk750", "qscaled-chunk512"}
	if v := os.Getenv("BONSAIAI_TEST_QNN_ATTN_FORMS"); v != "" {
		forms = strings.Split(v, ",")
	}
	for _, form := range forms {
		part := &milpart.Part{Name: "attn", Model: "test", Body: func(g *milpart.Graph) {
			q, k, v := g.Input("q", 1, H, N, D), g.Input("k", 1, H, N, D), g.Input("v", 1, H, N, D)
			switch form {
			case "sdpa":
				g.Output(g.QChunkAttention(q, k, v, sc, nil, 0))
			case "qscaled":
				g.Output(g.QChunkAttention(g.Scale(q, float32(sc)), k, v, 1, nil, 0))
			case "chunk512":
				g.Output(g.QChunkAttention(q, k, v, sc, nil, 512))
			case "chunk256":
				g.Output(g.QChunkAttention(q, k, v, sc, nil, 256))
			case "chunk750":
				g.Output(g.QChunkAttention(q, k, v, sc, nil, 750))
			case "qscaled-chunk512":
				g.Output(g.QChunkAttention(g.Scale(q, float32(sc)), k, v, 1, nil, 512))
			case "qscaled-chunk256":
				g.Output(g.QChunkAttention(g.Scale(q, float32(sc)), k, v, 1, nil, 256))
			case "qscaled-chunk300":
				g.Output(g.QChunkAttention(g.Scale(q, float32(sc)), k, v, 1, nil, 300))
			case "qscaled-heads": // a head at a time
				var outs []*mlpackage.Var
				qs := g.Scale(q, float32(sc))
				for h := range H {
					outs = append(outs, g.QChunkAttention(g.Slice(qs, 1, h, h+1), g.Slice(k, 1, h, h+1), g.Slice(v, 1, h, h+1), 1, nil, 0))
				}
				g.Output(g.Concat(1, outs...))
			case "scores": // the scores and their softmax alone, scaled q
				s := g.MatMul(g.Scale(q, float32(sc)), k, false, true)
				g.Output(g.Op("softmax", map[string]any{"x": s, "axis": g.B.ScalarI32(-1)}, s.Shape...))
			case "qk": // the scores alone
				g.Output(g.MatMul(q, k, false, true))
			}
		}}
		path := filepath.Join(t.TempDir(), form+".mlpackage")
		if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
			t.Fatal(err)
		}
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Errorf("%s: %v", form, err)
			continue
		}
		got := runHTP(t, m, in)
		if want == nil && !strings.HasPrefix(form, "qk") && form != "scores" {
			want = runCPU(t, path, in)
		}
		if form == "qk" || form == "scores" {
			got = want // not the attention's output
		}
		start := time.Now()
		for range 5 {
			if err := m.Run(); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("%-16s %v a run, relative error %.3g, ops %v", form, (time.Since(start) / 5).Round(10*time.Microsecond), relErr(got, want), m.Program.Ops)
		m.Close()
	}
}

// TestFFNRows times MOSS-SoundEffect's DiT feed-forward (1536 → 8960, GELU's tanh form, → 1536)
// over the rows BONSAIAI_TEST_QNN_FFN_ROWS (1500,1536) on the HTP.
func TestFFNRows(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_QNN_TIMING") == "" {
		t.Skip("BONSAIAI_TEST_QNN_TIMING not set")
	}
	b := backend(t)
	rowsList := []int{1500, 1536}
	if v := os.Getenv("BONSAIAI_TEST_QNN_FFN_ROWS"); v != "" {
		rowsList = nil
		for _, f := range strings.Split(v, ",") {
			n, _ := strconv.Atoi(f)
			rowsList = append(rowsList, n)
		}
	}
	C, F := 1536, 8960 // BONSAIAI_TEST_QNN_FFN_DIMS=C,F (Whisper's 1280,5120, Anima's 2048,8192)
	if v := os.Getenv("BONSAIAI_TEST_QNN_FFN_DIMS"); v != "" {
		fmt.Sscanf(v, "%d,%d", &C, &F)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	vals := func(n int, s float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * s
		}
		return v
	}
	w1, w2 := vals(F*C, 0.03), vals(C*F, 0.01)
	for _, rows := range rowsList {
		for _, form := range strings.Split(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_FFN_FORMS"), "ffn"), ",") {
			part := &milpart.Part{Name: "ffn", Model: "test", Body: func(g *milpart.Graph) {
				x := g.Input("x", 1, rows, C)
				h := g.LinearConst(x, "w1", w1, F, nil)
				switch form {
				case "ffn":
					h = g.Op("gelu", map[string]any{"x": h, "mode": g.Str("TANH_APPROXIMATION")}, h.Shape...)
					g.Output(g.LinearConst(h, "w2", w2, C, nil))
				case "exact": // the GELU exact (the HTP's Gelu, which fuses into the linear)
					h = g.Op("gelu", map[string]any{"x": h, "mode": g.Str("EXACT")}, h.Shape...)
					g.Output(g.LinearConst(h, "w2", w2, C, nil))
				case "up": // the first linear alone
					g.Output(g.Scale(h, 1))
				case "gelu": // the first linear and the GELU
					g.Output(g.Op("gelu", map[string]any{"x": h, "mode": g.Str("TANH_APPROXIMATION")}, h.Shape...))
				}
			}}
			path := filepath.Join(t.TempDir(), "ffn.mlpackage")
			if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
				t.Fatal(err)
			}
			m, err := qnnlower.OpenPackage(b, path)
			if err != nil {
				t.Fatal(err)
			}
			runHTP(t, m, map[string][]float32{"x": vals(rows*C, 1)})
			start := time.Now()
			for range 5 {
				if err := m.Run(); err != nil {
					t.Fatal(err)
				}
			}
			per := time.Since(start) / 5
			flops := 2 * float64(rows) * float64(C) * float64(F)
			if form == "ffn" || form == "exact" {
				flops *= 2
			}
			t.Logf("%-5s %4d rows %d→%d: %v a run (%.1f TFLOPS), ops %v", form, rows, C, F, per.Round(10*time.Microsecond), flops/per.Seconds()/1e12, m.Program.Ops)
			m.Close()
		}
	}
}
