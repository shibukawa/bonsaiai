package chat

import (
	"maps"
	"testing"
)

// The names the keys of the shared layers and of Qualcomm's packages stand on: a change makes
// every entry of the NAS another.
func TestAddModelFiles(t *testing.T) {
	m := Model{Repo: "org/model@abc", File: "model.gguf",
		SHA256: map[string]string{"model.gguf": "ABCDEF"}, With: map[string]string{"vae": "org/vae"}}
	r := map[string]string{"source": m.Repo}
	addModelFiles(r, m)
	want := map[string]string{"source": "org/model@abc", "file": "model.gguf", "sha256:model.gguf": "abcdef", "with:vae": "org/vae"}
	if !maps.Equal(r, want) {
		t.Errorf("got %v, want %v", r, want)
	}
	r = map[string]string{}
	addModelFiles(r, Model{Repo: "org/model"})
	if len(r) != 0 {
		t.Errorf("a model of no file, digest or companion added %v", r)
	}
}
