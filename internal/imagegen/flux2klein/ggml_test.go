package flux2klein

import (
	"context"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// TestGGMLAgainstQNN reads a prompt and runs the DiT at 1024 x 1024 with the QNN export
// BONSAIAI_TEST_FLUX2_EXPORT, then with its text encoder and DiT on ggml's graphs from the
// ggml-hexagon package BONSAIAI_TEST_FLUX2_GGML: the text rows' and the velocity's cosine, the
// times and the memory. FLUX2_GGML_ONLY runs ggml's alone; FLUX2_SIGMAS the steps' sigmas by
// index (0,1,2: a NaN or inf of the HTP's fp16 shows at the later ones); FLUX2_REF_V0 is QNN's
// velocity of the first step to compare with (bonsaiai-image generate --dump's v_0.bf16).
func TestGGMLAgainstQNN(t *testing.T) {
	export, dir := os.Getenv("BONSAIAI_TEST_FLUX2_EXPORT"), os.Getenv("BONSAIAI_TEST_FLUX2_GGML")
	if export == "" || dir == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_FLUX2_EXPORT, BONSAIAI_TEST_FLUX2_GGML or " + ggml.EnvDir + " not set")
	}
	ctx := context.Background()
	dev, _, err := llm.OpenDevice(ctx, llm.BackendQNN, "")
	if err != nil {
		t.Fatal(err)
	}
	mem := func(what string) {
		p, c := memoryGiB()
		t.Logf("memory %s: private %.2f GiB, the system's commit %.2f GiB", what, p, c)
	}
	mem("before")
	const prompt = "a red fox sitting in a snowy forest at dawn, detailed fur, soft light"
	run := func(useGGML bool) (rows, v []float32) {
		var p *Pipeline
		var err error
		if useGGML {
			p, err = OpenGGML(ctx, dev, export, dir, 1024, 1024, os.Stderr)
		} else {
			p, err = OpenAt(ctx, dev, export, 1024, 1024, nil)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer p.Close()
		p.Logf = t.Logf
		mem("opened")
		order := []int{0, 1, 2}
		if v := os.Getenv("FLUX2_SIGMAS"); v != "" { // the steps' sigmas by index, in order
			order = nil
			for _, f := range strings.Split(v, ",") {
				n, _ := strconv.Atoi(f)
				order = append(order, n)
			}
		}
		for i, si := range order {
			t0 := time.Now()
			c, err := p.Encode(ctx, prompt)
			if err != nil {
				t.Fatal(err)
			}
			t1 := time.Now()
			mem("the text read")
			sig := p.Sigmas(4)
			vs, err := p.prog.velocities0(ctx, c.rows, p.Noise(7), sig[si])
			if err != nil {
				t.Fatal(err)
			}
			mem("a step run")
			nan, inf, big := 0, 0, 0.0
			for _, x := range vs {
				switch {
				case x != x:
					nan++
				case math.IsInf(float64(x), 0):
					inf++
				default:
					big = max(big, math.Abs(float64(x)))
				}
			}
			t.Logf("sigma %.3f: %d NaN, %d inf of %d, the largest %.4g", sig[si], nan, inf, len(vs), big)
			if ref := os.Getenv("FLUX2_REF_V0"); ref != "" && si == 0 {
				// QNN's velocity of the first step (bonsaiai-image generate --dump's v_0.bf16)
				raw, err := os.ReadFile(ref)
				if err != nil {
					t.Fatal(err)
				}
				q := make([]float32, len(raw)/2)
				for j := range q {
					q[j] = math.Float32frombits(uint32(raw[2*j])<<16 | uint32(raw[2*j+1])<<24)
				}
				t.Logf("the first step's velocity against QNN's: cosine %.5f", cosine(vs, q))
			}
			t.Logf("ggml %v run %d: the text %.2f s, a step %.2f s", useGGML, i, t1.Sub(t0).Seconds(), time.Since(t1).Seconds())
			rows, v = c.rows, vs
		}
		return rows, v
	}
	gr, gv := run(true)
	if os.Getenv("FLUX2_GGML_ONLY") != "" {
		return
	}
	qr, qv := run(false)
	t.Logf("text rows cosine %.5f, velocity cosine %.5f", cosine(gr, qr), cosine(gv, qv))
}

// velocities0 is the DiT's velocity of one picture's latents x under its text rows at sigma,
// text to image.
func (e *progEngine) velocities0(ctx context.Context, rows, x []float32, sigma float64) ([]float32, error) {
	if err := e.openDiT(ctx, nil); err != nil {
		return nil, err
	}
	vs, err := e.velocities(ctx, [][]float32{rows}, [][]float32{x}, nil, nil, sigma)
	if err != nil {
		return nil, err
	}
	return vs[0], nil
}

func cosine(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return ab / math.Sqrt(aa*bb)
}
