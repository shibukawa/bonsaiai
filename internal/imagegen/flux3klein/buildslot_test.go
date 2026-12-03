package flux3klein

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// An export of the family's folder (FLUX.3-klein, which names no model) gets its slot in its
// build record when its conversion started for the model (Prepare's llm.Starting): without it the
// NAS's v6 had none, and models pin took nothing (2026-12-04). The statistics here: a build's
// name ("x2").
func TestBuildRecordSlot(t *testing.T) {
	t.Setenv("BONSAIAI_CACHE", t.TempDir())
	m, ok := chat.Lookup("flux-3-image-klein")
	if !ok {
		t.Skip("no flux-3-image-klein in the definitions")
	}
	p := filepath.Join(chat.RepoDir(StatsRepo), StatsFile)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	slots, err := chat.SlotsOf(context.Background(), m, "M1")
	if err != nil || len(slots) != 1 {
		t.Fatalf("slots %v, %v", slots, err)
	}
	var name string
	for _, n := range slots {
		name = n
	}
	export := filepath.Join(chat.ModelsDir(), "FLUX.3-klein", name)
	if err := os.MkdirAll(export, 0o755); err != nil {
		t.Fatal(err)
	}
	llm.Starting(chat.WithModel(context.Background(), m), export)
	b := llm.BuildOf(export)
	if b == nil || b.Slot != "image" {
		t.Fatalf("the build record of %s: %+v, want the slot image", name, b)
	}
}
