package qwen4

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// state-rows: a step of 3 tokens with its rows and windows output whole, brought back to its
// first token by the host (ReplayState, the window's rows after it), is what a step of that
// token alone leaves.
func TestStateRowsReplay(t *testing.T) {
	c, w := tiny(t)
	ids := longIDs()
	x, ngram := inputs16(t, c, w, ids)
	d, pe := c.HiddenSize, c.PLEEmbedDim
	const cache = 52
	run := func(q, valid int, params map[string]string) map[string][]float32 {
		parts := partsOf(t, c, w, llm.Options{Seq: q, Cache: cache, Format: "fp16", FormatFor: []string{"lm_head=fp16"}, Params: params})
		xs, ng := make([]float32, q*d), make([]float32, q*pe)
		copy(xs, x[:valid*d])
		copy(ng, ngram[:valid*pe])
		vals := map[string][]float32{"ngram": ng}
		for k, v := range c.StepInputs(0, valid, q, cache) {
			vals[k] = v
		}
		for _, pt := range parts {
			for _, f := range pt.ins {
				if llm.CacheInput(f.Name) {
					n := 1
					for _, v := range f.Shape {
						n *= v
					}
					vals[f.Name] = make([]float32, n)
				}
			}
		}
		_, outs, _ := chain(t, c, w, parts, xs, vals, valid)
		return outs
	}
	three := run(3, 3, map[string]string{"state-rows": "1"})
	one := run(1, 1, nil)
	f16 := func(v []float32) []byte {
		b := make([]byte, 2*len(v))
		vecops.F32ToF16(b, v)
		return b
	}
	rel := func(a, b []float32) float64 {
		var e, n float64
		for i := range a {
			e += float64(a[i]-b[i]) * float64(a[i]-b[i])
			n += float64(b[i]) * float64(b[i])
		}
		return math.Sqrt(e / max(n, 1e-30))
	}
	hv, dk, dv := c.LinearValueHeads, c.LinearKeyDim, c.LinearValueDim
	states, windows := 0, 0
	for name, want := range one {
		base, ok := strings.CutSuffix(name, "_new")
		if !ok {
			continue
		}
		switch {
		case strings.HasPrefix(base, "st_rec_"):
			rows, ok := three[base+"_rows"]
			if !ok {
				t.Fatalf("%s_rows not output", base)
			}
			after := make([]byte, 2*len(want))
			if err := c.ReplayState(base, make([]byte, 2*hv*dk*dv), f16(rows), []int{1, hv, 3, dk + dv + 2}, 1, after); err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(want))
			vecops.F16ToF32(got, after)
			if e := rel(got, want); e > 2e-2 {
				t.Errorf("%s replayed to the first token: relative error %.3g", base, e)
			}
			states++
		case strings.HasPrefix(base, "win_"):
			whole := three[name] // the window and the step's 3 rows
			n := len(want)       // the window's rows × channels
			ch := (len(whole) - n) / 3
			got := whole[ch : ch+n] // the window after the first token
			if e := rel(got, want); e > 2e-2 {
				t.Errorf("%s after the first token: relative error %.3g", base, e)
			}
			windows++
		}
	}
	if states == 0 || windows == 0 {
		t.Fatalf("checked %d states and %d windows", states, windows)
	}
	t.Log(fmt.Sprintf("%d states and %d windows", states, windows))
}
