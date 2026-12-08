package sfx

import (
	"context"
	"github.com/shibukawa/bonsaiai/internal/recipe/recipetest"
	"os"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// TestPinnedExports: on Core AI Prepare takes the exports models.yaml pins for their slots,
// whatever formats the recipe now gives; without a pin, or with a format of the definitions'
// settings, those a build names; the decoder's by the way the recipe writes its operations on
// the Neural Engine, a slot of each architecture (h13g: as they are, h15g: sin natively).
func TestPinnedExports(t *testing.T) {
	const name = "MOSS-SoundEffect-v2.0"
	base, err := recipe.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	layer, err := recipe.DecodeLayer("test", []byte("version: 1\nmodels:\n  "+name+":\n    apple:\n      convert: {text_format: lut8, dit_format: fp16}\n"))
	if err != nil {
		t.Fatal(err)
	}
	was, _ := recipe.Get()
	recipe.Set(base.Over(layer))
	t.Cleanup(func() { recipe.Set(was) })

	// the definitions' pins of the model left out: "no pin" is of no pin at all (pinnedExport
	// takes the definitions' model of s.Model's name too, which models.yaml pins since 2026-12-03)
	for i := range chat.Catalog {
		if chat.Catalog[i].Name == name {
			c := chat.Catalog[i]
			t.Cleanup(func() { chat.Catalog[i] = c })
			chat.Catalog[i].Pins, chat.Catalog[i].Slots, chat.Catalog[i].RunExports = nil, nil, nil
		}
	}
	m := chat.Model{Name: name, Kind: chat.KindSFX, Machine: 16}
	slots, err := chat.SlotsOf(context.Background(), m, "M1")
	if err != nil || slots[PartText] != "bonsaiai-text-r1-lut8.coreai" || slots[PartDit] != "bonsaiai-dit-r2-fp16.coreai" ||
		slots["dac/h13g"] != "bonsaiai-dac-r3-fp16.coreai" || slots["dac/h15g"] != "bonsaiai-dac-r3-fp16-sin-native.coreai" || len(slots) != 2+len(recipe.Archs) {
		t.Fatalf("slots %v, %v", slots, err)
	}
	free := chat.WithModel(context.Background(), m)
	m.Slots = map[string]map[string]chat.Pin{chat.CoreAITarget: {
		PartText:   {Export: "bonsaiai-text-r1-fp16.coreai", At: "v3", Digest: "sha256:00"},
		PartDit:    {Export: "bonsaiai-dit-r1-lut8.coreai", At: "v3", Digest: "sha256:00"},
		"dac/h13g": {Export: "bonsaiai-dac-r3-fp16.coreai", At: "v3", Digest: "sha256:00"},
		"dac/h15g": {Export: "bonsaiai-dac-r3-fp16-sin-native.coreai", At: "v3", Digest: "sha256:00"},
	}}
	ctx := chat.WithModel(context.Background(), m)
	s := Setup{Machine: 16, Backend: llm.BackendCoreAI, Model: name, Arch: "h13g"}
	check := func(what string, ctx context.Context, s Setup, text, dit, dac string) {
		t.Helper()
		got, err := Exports(ctx, s, nil)
		if err != nil || got[PartText] != text || got[PartDit] != dit || got[PartDAC] != dac {
			t.Errorf("%s: %v, %v (want %s, %s, %s)", what, got, err, text, dit, dac)
		}
	}
	recipetest.NoReads(t, "the pinned exports", func() {
		check("pinned", ctx, s, "bonsaiai-text-r1-fp16", "bonsaiai-dit-r1-lut8", "bonsaiai-dac-r3-fp16")
	})
	check("no pin", free, s, "bonsaiai-text-r1-lut8", "bonsaiai-dit-r2-fp16", "bonsaiai-dac-r3-fp16")
	s.Arch = "h15g"
	check("pinned on h15g", ctx, s, "bonsaiai-text-r1-fp16", "bonsaiai-dit-r1-lut8", "bonsaiai-dac-r3-fp16-sin-native")
	s.TextFormat = "fp16"
	check("the settings' text format", ctx, s, "bonsaiai-text-r1-fp16", "bonsaiai-dit-r1-lut8", "bonsaiai-dac-r3-fp16-sin-native")
	s.TextFormat, s.DitFormat = "", "fp16"
	check("the settings' DiT format", ctx, s, "bonsaiai-text-r1-fp16", "bonsaiai-dit-r2-fp16", "bonsaiai-dac-r3-fp16-sin-native")
	s.DitFormat = ""
	got, err := Exports(ctx, s, func(string) bool { return false })
	if err != nil || got[PartText] != "bonsaiai-text-r1-lut8" {
		t.Errorf("pinned, not here: %v, %v (want the recipe's)", got, err)
	}
}

// TestBuilt: a run takes the text encoder's format and the DiT's group from the exports' build
// records; of exports made before them, the format in the text encoder's name and the recipe's
// group.
func TestBuilt(t *testing.T) {
	dir := t.TempDir()
	exports := map[string]string{PartText: "bonsaiai-text-r1-lut8", PartDit: "bonsaiai-dit-r1-lut8", PartDAC: "bonsaiai-dac-r3-fp16-sin-native"}
	for _, name := range exports {
		e, _ := llm.CoreAIExport(dir, name)
		if err := os.MkdirAll(e, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	at := func(part string) string { e, _ := llm.CoreAIExport(dir, exports[part]); return e }
	five := func() (int, error) { return 5, nil }
	if text, group, lengths, err := built(dir, exports, five); err != nil || text != "lut8" || group != 5 || lengths != nil {
		t.Errorf("no build records: %s %d %v %v (want the name's lut8, the recipe's 5, no lengths)", text, group, lengths, err)
	}
	rw := map[string]string{"sin": "native", "other": "x"}
	for part, slot := range map[string]string{PartText: PartText, PartDit: PartDit, PartDAC: DACSlot("h15g")} {
		if err := recordBuild(at(part), part, slot, "fp16", "lut8", 6, Lengths, rw); err != nil {
			t.Fatal(err)
		}
	}
	// the text format the record says, not the name's
	if text, group, lengths, err := built(dir, exports, five); err != nil || text != "fp16" || group != 6 || !slices.Equal(lengths, Lengths) {
		t.Errorf("build records: %s %d %v %v (want fp16, 6, %v)", text, group, lengths, err, Lengths)
	}
	b, err := llm.ReadBuild(at(PartDAC))
	if err != nil || b.Slot != "dac/h15g" || len(b.Rewrites) != 1 || b.Rewrites["sin"] != "native" || b.PartFormat("dac-0") != "fp16" {
		t.Errorf("the decoder's record %+v, %v", b, err)
	}
	if err := recordBuild(at(PartDit), PartDit, PartDit, "fp16", "lut8", 7, nil, nil); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := built(dir, exports, five); err == nil {
		t.Error("a group of 7 of 30 blocks: no error")
	}
}
