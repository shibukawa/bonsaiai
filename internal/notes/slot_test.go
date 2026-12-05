package notes

import (
	"context"
	"github.com/shibukawa/bonsaiai/internal/recipe/recipetest"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// TestPinnedProgram: on Core AI the program is the export models.yaml pins for the slot, whatever
// format the recipe now gives; without a pin, and on Core ML, the name a build gives it.
func TestPinnedProgram(t *testing.T) {
	overRecipe(t, "basic-pitch", "{format: lut8}")
	pinned := ProgramName("fp16")
	m := chat.Model{Name: "basic-pitch", Kind: chat.KindNotes}
	free := chat.WithModel(context.Background(), m)
	m.Slots = map[string]map[string]chat.Pin{chat.CoreAITarget: {Slot: {Export: pinned + ".coreai", At: "v4", Digest: "sha256:00"}}}
	ctx := chat.WithModel(context.Background(), m)
	s := Setup{Dir: t.TempDir(), Backend: llm.BackendCoreAI}
	recipetest.NoReads(t, "the pinned program", func() {
		if got, err := ProgramStem(ctx, s); err != nil || got != pinned {
			t.Errorf("pinned: %q, %v (want %q)", got, err, pinned)
		}
	})
	if got, err := ProgramStem(free, s); err != nil || got != ProgramName("lut8") {
		t.Errorf("no pin: %q, %v (want the recipe's lut8)", got, err)
	}
	s.Backend = llm.BackendCoreML
	if got, err := ProgramStem(ctx, s); err != nil || got != ProgramName("fp16") {
		t.Errorf("Core ML: %q, %v (want the code's fp16)", got, err)
	}
	slots, err := chat.SlotsOf(context.Background(), m, "")
	if err != nil || slots[Slot] != ProgramName("lut8")+".coreai" {
		t.Errorf("slots %v, %v", slots, err)
	}
}

// overRecipe sets the recipes to the built-in ones with model's apple.convert merged with
// convert (YAML), for the test.
func overRecipe(t *testing.T, model, convert string) {
	t.Helper()
	base, err := recipe.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	layer, err := recipe.DecodeLayer("test", []byte("version: 1\nmodels:\n  "+model+":\n    apple:\n      convert: "+convert+"\n"))
	if err != nil {
		t.Fatal(err)
	}
	was, _ := recipe.Get()
	recipe.Set(base.Over(layer))
	t.Cleanup(func() { recipe.Set(was) })
}
