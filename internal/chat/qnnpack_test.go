package chat

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
)

// A model that is no chat model has its package for an HTP at the model's version, by the
// package's name, and another key for other settings, another architecture or other files.
func TestQNNPackPlace(t *testing.T) {
	m := Model{Name: "M", Kind: KindMusic, Repo: "o/m@0123", RepoFiles: map[string][]string{"checkpoint": {"checkpoints/small.safetensors"}},
		Targets: map[string]int{cache.QNNTarget: 3}}
	k := QNNPack{Model: m, Export: "music", Run: map[string]string{"format": ""}}
	p, _, ok := k.place("v81")
	if !ok {
		t.Fatal("no place")
	}
	if p.entry.Path != "converted/M/qnn-v81/music/v3" || p.entry.Kind != QNNPrebuiltKind || p.entry.Target != "qnn-v81" {
		t.Fatalf("place %+v", p.entry)
	}
	if m.Targets[cache.QNNTarget+"-v81"] != 0 {
		t.Fatal("the model's targets were changed")
	}
	if dir := k.Dir("MODELDIR", "v81"); dir != filepath.Join("MODELDIR", "qnn-v81", "M", "music") {
		t.Fatalf("folder %s", dir)
	}
	// two models of one directory (Anima-Turbo and Anima-Aesthetic) keep their packages apart
	other := k
	other.Model.Name = "N"
	if other.Dir("MODELDIR", "v81") == k.Dir("MODELDIR", "v81") {
		t.Fatal("two models' packages in one folder")
	}
	for name, other := range map[string]func() (place, bool){
		"another architecture": func() (place, bool) { q, _, ok := k.place("v73"); return q, ok },
		"another format": func() (place, bool) {
			q, _, ok := QNNPack{Model: m, Export: "music-format-int8", Run: map[string]string{"format": "int8"}}.place("v81")
			return q, ok
		},
		"another checkpoint": func() (place, bool) {
			o := m
			o.RepoFiles = map[string][]string{"checkpoint": {"checkpoints/base.safetensors"}}
			q, _, ok := QNNPack{Model: o, Export: "music", Run: k.Run}.place("v81")
			return q, ok
		},
	} {
		q, ok := other()
		if !ok || q.entry.Key == p.entry.Key {
			t.Errorf("%s: the same key (%v)", name, ok)
		}
	}
	// without a version: v0-HASH, as the other targets
	m.Targets = nil
	if q, _, _ := (QNNPack{Model: m, Export: "music", Run: k.Run}).place("v81"); !strings.HasPrefix(q.entry.Path, "converted/M/qnn-v81/music/v0-") {
		t.Fatalf("place %s", q.entry.Path)
	}
	// no package of a model the definitions do not have, nor for an HTP the recipes compile for none
	if _, _, ok := (QNNPack{Export: "music"}).place("v81"); ok {
		t.Error("a place for no model")
	}
	if _, _, ok := k.place("v1"); ok {
		t.Error("a place for an HTP model-recipes.yaml compiles for none")
	}
	if got := QNNPackManifest(filepath.Join("d", "mrt2-small-depth-r2-fp16.mlpackage")); got != "mrt2-small-depth-r2-fp16.parts.json" {
		t.Errorf("manifest %s", got)
	}
}
