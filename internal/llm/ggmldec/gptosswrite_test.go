package ggmldec

import (
	"math"
	"os"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// TestDequantMXFP4 reads an expert of the test model's MXFP4 experts with dequantMXFP4 and with
// ggml's CPU (the matrix times one-hot columns): the same values.
func TestDequantMXFP4(t *testing.T) {
	path := os.Getenv("BONSAIAI_TEST_GPTOSS_GGUF")
	if path == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_GPTOSS_GGUF or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	raw, err := f.Bytes("blk.3.ffn_down_exps.weight")
	if err != nil {
		t.Fatal(err)
	}
	const n = 2880
	raw = raw[:n*n/32*17] // the first expert
	vals := make([]float32, n*n)
	dequantMXFP4(raw, vals)
	cd, err := l.DeviceByName("CPU")
	if err != nil {
		t.Fatal(err)
	}
	cb, err := l.Open(cd)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close(cb)
	c, err := l.NewCtx(4, 2048)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Free()
	cols := []int{0, 1, 17, 31, 32, 1000, n - 1}
	wt := c.New2D(ggml.Type(gguf.MXFP4), n, n)
	xt := c.New2D(ggml.F32, n, int64(len(cols)))
	out := c.MulMat(wt, xt)
	buf, err := c.Alloc(cb)
	if err != nil {
		t.Fatal(err)
	}
	defer l.FreeBuffer(buf)
	ggml.Set(l, wt, raw)
	x := make([]float32, n*len(cols))
	for j, col := range cols {
		x[j*n+col] = 1
	}
	ggml.Set(l, xt, x)
	if err := l.Compute(cb, l.NewGraph(c.C, out)); err != nil {
		t.Fatal(err)
	}
	res := make([]float32, n*len(cols))
	ggml.Get(l, out, res)
	var worst float64
	for j, col := range cols {
		for r := range n {
			v := float64(vals[r*n+col])
			worst = math.Max(worst, math.Abs(float64(res[j*n+r])-v)/max(1e-3, math.Abs(v)))
		}
	}
	// the CPU's product rounds its other operand to Q8_0: 1 exactly
	if worst > 1e-3 {
		t.Fatalf("dequantMXFP4 against ggml's CPU: a relative difference of %g", worst)
	}
}

// TestGptOssRequant steps GPTOSS_STEPS tokens of the text GPTOSS_KL_TEXT through the test model
// and through BONSAIAI_TEST_GPTOSS_SMALL (its package quantized again: the recipe's requant, as
// chat.MakeGGMLPackageFor writes it), one loaded after the other on the HTP: the mean KL of the
// second's logits against the first's and their top-1 agreement (gpt-oss-20b's q2k: 0.43, 195 of
// 300 over 300 tokens of docs/design/qualcomm-hexagon.ja.md).
func TestGptOssRequant(t *testing.T) {
	small, text := os.Getenv("BONSAIAI_TEST_GPTOSS_SMALL"), os.Getenv("GPTOSS_KL_TEXT")
	if small == "" || text == "" {
		t.Skip("BONSAIAI_TEST_GPTOSS_SMALL or GPTOSS_KL_TEXT not set")
	}
	raw, err := os.ReadFile(text)
	if err != nil {
		t.Fatal(err)
	}
	steps := envInt("GPTOSS_STEPS", 300)
	run := func(path string) [][]float32 {
		m, tok := openKind(t, "GPTOSS", "", path, 4096, openGptOss)
		defer m.Close()
		toks := tok.Encode(gptOssPrompt(string(raw)))
		var out [][]float32
		for _, x := range toks[:min(steps, len(toks))] {
			lg, err := m.Forward([]int32{x}, false)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, append([]float32(nil), lg...))
		}
		return out
	}
	a, b := run(""), run(small)
	var kl float64
	agree := 0
	for i := range a {
		kl += klLogits(a[i], b[i])
		if argmax(a[i]) == argmax(b[i]) {
			agree++
		}
	}
	t.Logf("%s against the package: mean KL %.4f, top-1 %d/%d", small, kl/float64(len(a)), agree, len(a))
}

// klLogits is KL(softmax(p) || softmax(q)).
func klLogits(p, q []float32) float64 {
	lse := func(x []float32) float64 {
		m := float64(x[0])
		for _, v := range x {
			m = math.Max(m, float64(v))
		}
		var s float64
		for _, v := range x {
			s += math.Exp(float64(v) - m)
		}
		return m + math.Log(s)
	}
	lp, lq := lse(p), lse(q)
	var kl float64
	for i := range p {
		a := float64(p[i]) - lp
		kl += math.Exp(a) * (a - (float64(q[i]) - lq))
	}
	return kl
}
