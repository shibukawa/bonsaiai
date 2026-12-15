package engine

import (
	"github.com/shibukawa/bonsaiai/ai/sound/internal/bridge"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// MOSS-SoundEffect on Qualcomm's Hexagon NPU with its DiT on ggml's graphs (model-recipes.yaml
// qualcomm.ggml, sfx.LoadGGML): the ggml-hexagon package beside the QNN programs of the text
// encoder, the context and the decoder.

func init() {
	// a record of the QNN programs moves to ggml's graphs where the recipe runs the DiT there,
	// and back where it does not (chat.GGMLRecordUsable)
	bridge.Roles["sfx"].Usable = chat.GGMLRecordUsable
}

// ggmlEffect reports whether e's model runs its DiT on ggml's graphs here.
func ggmlEffect(e airole.PrepareEnv) bool {
	return e.NPU.Format == llm.BackendQNN && !e.NPU.CPU(e.Model) && chat.GGMLRecipeOf(e.Base) != nil && chat.GGMLHere()
}

// prepareEffectGGML is the QNN package's files with the ggml-hexagon package beside them; false
// when the model does not run on ggml's graphs here or a package is missing (prepareEffect then
// prepares the programs here, addEffectGGML adding the ggml package to them).
func prepareEffectGGML(e airole.PrepareEnv) (airole.Files, bool, error) {
	var f airole.Files
	if !ggmlEffect(e) {
		return f, false, nil
	}
	g, ok := chat.GGMLPackageOf(e.Ctx, e.Base, e.Log)
	if !ok {
		return f, false, nil
	}
	qf, ok := chat.QNNPackageFiles(e, "sfx")
	if !ok || qf.Path("context") == "" {
		return f, false, nil
	}
	setEffectGGML(e, &qf, g)
	return qf, true, nil
}

// addEffectGGML adds the ggml-hexagon package to programs prepared here, where the model runs its
// DiT on ggml's graphs.
func addEffectGGML(e airole.PrepareEnv, f *airole.Files) {
	if !ggmlEffect(e) {
		return
	}
	if g, ok := chat.GGMLPackageOf(e.Ctx, e.Base, e.Log); ok {
		setEffectGGML(e, f, g)
	}
}

func setEffectGGML(e airole.PrepareEnv, f *airole.Files, g string) {
	f.Set("ggml", g)
	f.SetValue("name", e.Base.Name)
	f.SetValue("backend", llm.BackendQNN)
	f.SetValue("recipe", chat.RecipeFingerprint(e.Base.Name, llm.BackendQNN)) // chat.GGMLRecordUsable
}
