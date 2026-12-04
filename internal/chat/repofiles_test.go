package chat

import (
	"context"
	"slices"
	"strings"
	"testing"
)

// The files of a model's repository the code reads (models.yaml files) come from the definitions:
// a file of one's own changes the targets and roles it names (a new release: other shards), the
// others stay, and a model of none is told by name.
func TestRepoFiles(t *testing.T) {
	if _, err := userFiles(t, `version: 1
models:
  FLUX.2-klein-4B:
    files:
      coreai: [transformer/a.safetensors, vae/b.safetensors]
`); err != nil {
		t.Fatal(err)
	}
	got, err := RepoFiles(context.Background(), "FLUX.2-klein-4B", "coreai")
	if err != nil || len(got) != 2 || got[0].Name != "transformer/a.safetensors" || got[1].Name != "vae/b.safetensors" {
		t.Fatalf("coreai: %v, %v", got, err)
	}
	m, _ := Lookup("FLUX.2-klein-4B")
	if amd, err := m.FilesFor("amd"); err != nil || !slices.Contains(amd, "model_index.json") {
		t.Errorf("amd (the built-in's, left): %v, %v", amd, err)
	}
	for _, c := range []struct{ model, role, want string }{
		{"YuNet", "model", "face_detection_yunet_2023mar.onnx"},
		{"swift-f0", "model", "model.onnx"},
		{"magenta-realtime-2-small", "checkpoint", "checkpoints/mrt2_small.safetensors"},
	} {
		m, _ := Lookup(c.model)
		if f, err := RepoFile(m, c.role); err != nil || f != c.want {
			t.Errorf("%s %s: %q, %v (want %q)", c.model, c.role, f, err, c.want)
		}
	}
	if _, err := RepoFiles(context.Background(), "LFM3-1.7B", "coreai"); err == nil || !strings.Contains(err.Error(), "LFM3-1.7B") {
		t.Errorf("a model of no files: %v", err)
	}
}
