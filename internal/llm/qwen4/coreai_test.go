package qwen4

import (
	"io"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
)

// The programs of a chat run convert for Core AI from a derived checkpoint (llm.ConvertAI): one
// that generates and one that reads prompts with the last row alone, cut at every layer's experts,
// whose manifest names the checkpoint's experts for the host.
func TestConvertAI(t *testing.T) {
	src, _ := tinyRelease(t)
	dir := filepath.Join(t.TempDir(), "derived")
	if err := DeriveMXFP4(qwen35.DirSource(src), "test", dir, io.Discard); err != nil {
		t.Fatal(err)
	}
	a, model, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors.index.json"), a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	opts := llm.Options{Seq: 1, Cache: 32, Format: "lut8", Params: map[string]string{}}
	pre := opts
	pre.Seq, pre.LastRow = 8, true
	base := filepath.Join(t.TempDir(), "m-c32")
	paths, err := llm.ConvertAI(a, model, w, base+"-q1-q8-last", "none", []llm.AIProgram{
		{Out: base + "-q1", Name: "q1", Options: opts},
		{Out: base + "-q8-last", Name: "q8-last", Options: pre},
	}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range paths {
		man, err := llm.ReadManifest(p)
		if err != nil {
			t.Fatal(err)
		}
		// layer 0 to its router, then a part a layer
		if len(man.Parts) != model.Layers()+1 || man.Experts == nil || man.Experts.Host == nil {
			t.Errorf("%s: %d parts, experts %+v", p, len(man.Parts), man.Experts)
		}
	}
}
