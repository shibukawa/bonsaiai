package transcribe

import (
	"context"
	"github.com/shibukawa/bonsaiai/internal/recipe/recipetest"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// TestPinnedExport: the export Prepare looks for is the one models.yaml pins for the slot,
// whatever format the recipe now gives; without a pin, or with a format of the definitions'
// settings, the name a build gives it.
func TestPinnedExport(t *testing.T) {
	const name = "whisper-large-v3-turbo"
	overRecipe(t, name, "{format: lut6}")
	pinned := ExportName("lut8", 448)
	m := chat.Model{Name: name, Kind: chat.KindTranscribe}
	free := chat.WithModel(context.Background(), m)
	m.Slots = map[string]map[string]chat.Pin{chat.CoreAITarget: {Slot: {Export: pinned + ".coreai", At: "v3", Digest: "sha256:00"}}}
	ctx := chat.WithModel(context.Background(), m)
	s := Setup{Name: name, Dir: t.TempDir()}
	recipetest.NoReads(t, "the pinned export", func() {
		if got := ExportStem(ctx, s, 448); got != pinned {
			t.Errorf("pinned: %q (want %q)", got, pinned)
		}
	})
	if got := ExportStem(free, s, 448); got != ExportName("lut6", 448) {
		t.Errorf("no pin: %q (want the recipe's lut6)", got)
	}
	s.Format = "fp16"
	if got := ExportStem(ctx, s, 448); got != ExportName("fp16", 448) {
		t.Errorf("the settings' format: %q (want fp16's)", got)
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
