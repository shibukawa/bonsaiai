package music

import (
	"context"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/recipe/recipetest"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// TestPlannedPrograms: Core AI's programs in their exports as prepare names them, Core ML's
// packages by their own names; the programs Open loads first.
func TestPlannedPrograms(t *testing.T) {
	s := Setup{Dir: "/m", Backend: llm.BackendCoreAI, Text: true, AudioStyle: true, Encoder: true}
	var got []string
	for _, p := range PlannedPrograms(context.Background(), s, func() string { return "lut8" }) {
		got = append(got, filepath.ToSlash(p.Path))
		if p.Opened != (len(got) <= 3) {
			t.Errorf("%s opened %v", p.Path, p.Opened)
		}
	}
	want := []string{
		"/m/mrt2-small-r2-lut8.coreai/temporal.aimodel",
		"/m/mrt2-small-r2-lut8.coreai/depth.aimodel",
		"/m/mrt2-spectrostream-decoder-t41-r4-fp16.coreai/decoder.aimodel",
		"/m/mrt2-spectrostream-encoder-t41-r4-fp16.coreai/encoder.aimodel",
		"/m/mrt2-musiccoca-text-r1-fp16.coreai/text.aimodel",
		"/m/mrt2-musiccoca-music-r1-fp16.coreai/music.aimodel",
	}
	if !slices.Equal(got, want) {
		t.Errorf("Core AI %q, want %q", got, want)
	}
	s.Backend, s.Text, s.AudioStyle, s.Encoder = llm.BackendCoreML, false, false, false
	got = nil
	for _, p := range PlannedPrograms(context.Background(), s, func() string { return "" }) {
		got = append(got, filepath.ToSlash(p.Path))
	}
	want = []string{"/m/mrt2-small-temporal-r2-lut8.mlpackage", "/m/mrt2-small-depth-r2-lut8.mlpackage", "/m/mrt2-small-decoder-t41-r4-fp16.mlpackage"}
	if !slices.Equal(got, want) {
		t.Errorf("Core ML %q, want %q", got, want)
	}
	// on Core AI a run reads no checkpoint (models.yaml's file of the model): its exports hold
	// what it had
	ai := Setup{Name: "magenta-realtime-2-small", Backend: llm.BackendCoreAI}
	ckpt := ai.Checkpoint()
	if ckpt != "checkpoints/mrt2_small.safetensors" {
		t.Fatalf("the checkpoint %q, want models.yaml's file", ckpt)
	}
	if f := PlannedFiles(ai, false); slices.Contains(f, ckpt) {
		t.Errorf("run files %q hold the checkpoint", f)
	}
	if f := PlannedFiles(ai, true); !slices.Contains(f, ckpt) {
		t.Errorf("conversion files %q lack the checkpoint", f)
	}
}

// TestPinnedExports: on Core AI the programs are in the exports models.yaml pins for their
// slots, whatever format the recipe now gives; without a pin, in the exports a build names in the
// recipe's format; a format of the definitions' settings takes the language model's of it.
func TestPinnedExports(t *testing.T) {
	const name = "magenta-realtime-2-small"
	base, err := recipe.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	layer, err := recipe.DecodeLayer("test", []byte("version: 1\nmodels:\n  "+name+":\n    apple:\n      convert: {format: lut6}\n"))
	if err != nil {
		t.Fatal(err)
	}
	was, _ := recipe.Get()
	recipe.Set(base.Over(layer))
	t.Cleanup(func() { recipe.Set(was) })

	m := chat.Model{Name: name, Kind: chat.KindMusic}
	slots, err := chat.SlotsOf(context.Background(), m, "")
	if err != nil || slots[SlotLM] != "mrt2-small-r2-lut6.coreai" || slots[CPUSlot("temporal")] != "mrt2-small-temporal-r2-lut6.mlpackage" || len(slots) != 11 {
		t.Fatalf("slots %v, %v", slots, err)
	}
	free := chat.WithModel(context.Background(), m)
	m.Slots = map[string]map[string]chat.Pin{chat.CoreAITarget: {
		SlotLM:   {Export: "mrt2-small-r2-lut8.coreai", At: "v4", Digest: "sha256:00"},
		SlotText: {Export: "mrt2-musiccoca-text-r1-fp16.coreai", At: "v4", Digest: "sha256:00"},
	}}
	ctx := chat.WithModel(context.Background(), m)
	s := Setup{Name: name, Dir: "/m", Backend: llm.BackendCoreAI, Text: true}
	lut6 := chat.RecipeValue(name, "", llm.BackendCoreAI, "format")
	recipetest.NoReads(t, "the pinned programs", func() {
		if got := PlannedPrograms(ctx, s, func() string { return lut6 })[0].Path; filepath.ToSlash(got) != "/m/mrt2-small-r2-lut8.coreai/temporal.aimodel" {
			t.Errorf("pinned: %s", got)
		}
	})
	if got := PlannedPrograms(free, s, func() string { return lut6 })[0].Path; filepath.ToSlash(got) != "/m/mrt2-small-r2-lut6.coreai/temporal.aimodel" {
		t.Errorf("no pin: %s", got)
	}
	// a pin of an export neither here nor in a source: made as a build names it
	if got := ExportNames(ctx, s, func() string { return lut6 }, func(string) bool { return false })[SlotLM]; got != "mrt2-small-r2-lut6" {
		t.Errorf("pinned, not here: %s", got)
	}
	s.Format = "fp16"
	if got := ExportNames(ctx, s, func() string { return "fp16" }, nil); got[SlotLM] != "mrt2-small-r2-fp16" || got[SlotText] != "mrt2-musiccoca-text-r1-fp16" {
		t.Errorf("the settings' format: %v", got)
	}
}

// TestPinnedPackages: for Core ML (the CPU of an AMD machine) the language model's packages are
// those models.yaml pins (CPUSlot) when they are here, named with no recipe read.
func TestPinnedPackages(t *testing.T) {
	const name = "magenta-realtime-2-small"
	m, ok := chat.Lookup(name)
	if !ok {
		t.Skip("no " + name)
	}
	dir := t.TempDir()
	m.Slots = map[string]map[string]chat.Pin{cache.CoreMLTarget: {}}
	for _, role := range []string{"temporal", "depth"} {
		stem := "mrt2-small-" + role + "-r2-pinned"
		m.Slots[cache.CoreMLTarget][CPUSlot(role)] = chat.Pin{Export: stem + ".mlpackage", At: "v5", Digest: "sha256:00"}
		pkg := filepath.Join(dir, stem+".mlpackage")
		if err := os.MkdirAll(pkg, 0o755); err != nil {
			t.Fatal(err)
		}
		os.WriteFile(pkg+".done", nil, 0o644)
	}
	s := Setup{Name: name, Dir: dir, Backend: llm.BackendCoreML}
	recipetest.NoReads(t, "the pinned packages", func() {
		ps := PlannedPrograms(chat.WithModel(context.Background(), m), s, func() string { t.Error("format read"); return "lut8" })
		if filepath.Base(ps[0].Path) != "mrt2-small-temporal-r2-pinned.mlpackage" || filepath.Base(ps[1].Path) != "mrt2-small-depth-r2-pinned.mlpackage" {
			t.Errorf("planned %s, %s", ps[0].Path, ps[1].Path)
		}
	})
}
