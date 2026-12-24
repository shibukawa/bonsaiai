package gemma4

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// TestAssistantAgainstTorch runs a step of the real assistant (BONSAIAI_TEST_ASSIST_DIR: its
// config.json and model.safetensors) on the CPU interpreter, on the inputs PyTorch's dumped
// (BONSAIAI_TEST_ASSIST_REF: x, the target's shared keys and values after a prompt of T tokens,
// and the step's y, h and hn, float32), in fp16 and lut8: the outputs' relative errors, and
// whether the token the host picks from them is PyTorch's draft.
func TestAssistantAgainstTorch(t *testing.T) {
	dir, ref := os.Getenv("BONSAIAI_TEST_ASSIST_DIR"), os.Getenv("BONSAIAI_TEST_ASSIST_REF")
	if dir == "" || ref == "" {
		t.Skip("BONSAIAI_TEST_ASSIST_DIR and BONSAIAI_TEST_ASSIST_REF are not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	a, err := ParseAssistant(raw)
	if err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors"), AssistantArch)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	var step struct {
		T, Pos, Draft int
	}
	b, err := os.ReadFile(filepath.Join(ref, "step.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &step); err != nil {
		t.Fatal(err)
	}
	read := func(name string) []float32 {
		raw, err := os.ReadFile(filepath.Join(ref, name+".f32"))
		if err != nil {
			t.Fatal(err)
		}
		v := make([]float32, len(raw)/4)
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		return v
	}
	f64 := func(v []float32) []float64 {
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = float64(x)
		}
		return out
	}
	const cache = 64
	feed := map[string][]float32{"x": read("x")}
	for name, v := range a.Rope(step.Pos) {
		feed[name] = v
	}
	for _, lt := range AssistantTypes {
		keys, hd := a.SharedKeys(lt, cache), a.Text.HeadDimOf(lt)
		seen := make([]bool, keys)
		for kv, kind := range []string{"k", "v"} {
			src := read(kind + "_" + lt) // (1, 1, T, hd)
			in := make([]float32, keys*hd)
			copy(in, src)
			feed[SharedInput(kind, lt)] = in
			if kv == 0 {
				for i := range step.T {
					seen[i] = true
				}
			}
		}
		feed["mask_"+lt] = AssistantMask(seen)
	}
	// the host's pick: the tokens of the best clusters scored against the embedding table
	f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := f.MapFile(); err != nil {
		t.Fatal(err)
	}
	ordRaw, err := f.Map("masked_embedding.token_ordering")
	if err != nil {
		t.Fatal(err)
	}
	embed, _, err := w.Get(a.Embedding())
	if err != nil {
		t.Fatal(err)
	}
	pick := func(y, hn []float32) int {
		per := a.Text.VocabSize / a.Centroids
		idx := make([]int, a.Centroids)
		for i := range idx {
			idx[i] = i
		}
		// the top centroid_intermediate_top_k clusters
		for i := range a.CentroidTopK {
			for j := i + 1; j < len(idx); j++ {
				if y[idx[j]] > y[idx[i]] {
					idx[i], idx[j] = idx[j], idx[i]
				}
			}
		}
		n := a.Text.HiddenSize
		best, bestScore := -1, math.Inf(-1)
		for _, c := range idx[:a.CentroidTopK] {
			for k := range per {
				tok := int(binary.LittleEndian.Uint64(ordRaw[8*(c*per+k):]))
				var s float64
				for j := range n {
					s += float64(hn[j]) * float64(embed[tok*n+j])
				}
				if s > bestScore {
					best, bestScore = tok, s
				}
			}
		}
		return best
	}
	for _, format := range []string{"fp16", "lut8"} {
		prog, ins, outs := buildCachedWith(t, func(bd *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error) {
			return a.BuildCached(bd, w, llm.Options{Seq: 1, Cache: cache, Format: format, Group: 16, Quant: "kmeans-minmax"})
		})
		got := program{prog, ins, outs, 0}.run(t, feed)
		ey, eh, en := relErr(got["y"], f64(read("y"))), relErr(got["h"], f64(read("h"))), relErr(got["hn"], f64(read("hn")))
		tok := pick(got["y"], got["hn"])
		t.Logf("%s: relative error y %.3g, h %.3g, hn %.3g; the pick %d, PyTorch's draft %d", format, ey, eh, en, tok, step.Draft)
		limit := 0.01 // lut8's tables are off by about a tenth (y 0.116, h 0.110, hn 0.089): the drafter's export is fp16
		if format != "fp16" {
			limit = 0.15
		}
		if ey > limit || eh > limit || en > limit {
			t.Errorf("%s: relative error y %.3g, h %.3g, hn %.3g over %g", format, ey, eh, en, limit)
		}
		if tok != step.Draft {
			t.Errorf("%s: the pick %d is not PyTorch's draft %d", format, tok, step.Draft)
		}
	}
}
