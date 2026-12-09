package lfm3

import (
	"fmt"
	"io"
	"math"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
)

// tap_K is the residual stream after layer K (Hugging Face's model.layers[K] output, counted from
// 0), as the reference computes it: in one part, and split at the attention, where layer 1 (full
// attention) ends in the part after the host attends and the last layer's is the stream the final
// norm reads. A session gives them a row a kept token (decode.Session.TapRows).
func TestTapsAgainstFP64(t *testing.T) {
	cfg := pagedConfig()
	w := llm.NewSynthetic(cfg)
	tokens := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5}
	_, layers := referenceLayers(t, cfg, w, tokens)
	emb, err := llm.Embed(w, cfg, tokens)
	if err != nil {
		t.Fatal(err)
	}
	taps := []int{1, 2, 4}
	params := map[string]string{"post-scale": "1", "taps": "1,2,4"}
	d := cfg.HiddenSize
	for _, c := range []struct {
		name  string
		q     int
		parts func() decode.Program
	}{
		{"whole q3", 3, func() decode.Program {
			return cpuProgram(t, writeParts(t, cfg, w, llm.Options{Seq: 3, Cache: 16, Format: "fp16", Params: params}, 1))
		}},
		{"paged q4", 4, func() decode.Program {
			opts := llm.Options{Seq: 4, Cache: 16, Paged: 4, Format: "fp16", Params: params}
			path, err := llm.Convert(Arch, cfg, w, t.TempDir()+"/m.mlpackage", "none", 0, opts, io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			man, err := llm.ReadManifest(path)
			if err != nil {
				t.Fatal(err)
			}
			allocated := 0
			return cpuPaged(t, man, &allocated)
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			s, err := decode.New(c.parts(), cfg)
			if err != nil {
				t.Fatal(err)
			}
			if !s.HasTaps() {
				t.Fatal("the programs output no taps")
			}
			worst := 0.0
			for pos := 0; pos < len(tokens); {
				v := min(c.q, len(tokens)-pos)
				var step [][]float32
				for i := range v {
					step = append(step, emb[(pos+i)*d:(pos+i+1)*d])
				}
				if _, err := s.Step(step); err != nil {
					t.Fatal(err)
				}
				rows := s.TapRows()
				if len(rows) != v {
					t.Fatalf("at %d: %d rows of taps for %d tokens", pos, len(rows), v)
				}
				for r, row := range rows {
					if len(row) != len(taps)*d {
						t.Fatalf("a row of %d values, want %d", len(row), len(taps)*d)
					}
					for j, k := range taps {
						worst = math.Max(worst, relErrRow(row[j*d:(j+1)*d], layers[k][pos+r]))
					}
				}
				pos += v
			}
			// (the caches hold fp16, the reference float64)
			if worst > 2e-3 {
				t.Errorf("relative error %g against the reference's layer outputs", worst)
			}
			t.Logf("worst relative error %.2g", worst)
		})
	}
}

func relErrRow(got []float32, ref []float64) float64 {
	var se, sr float64
	for i, r := range ref {
		e := float64(got[i]) - r
		se, sr = se+e*e, sr+r*r
	}
	return math.Sqrt(se / sr)
}

func TestTapsRejects(t *testing.T) {
	for _, v := range []string{"4", "-1", "2,1", "1,1", "x"} {
		if _, err := Taps(v, 4); err == nil {
			t.Errorf("taps %q accepted for 4 layers", v)
		}
	}
	if ks, err := Taps("0, 3", 4); err != nil || !slices.Equal(ks, []int{0, 3}) {
		t.Errorf("taps \"0, 3\": %v, %v", ks, err)
	}
	if _, err := Taps(fmt.Sprint(3), 4); err != nil {
		t.Error(err)
	}
}
