package engine

import (
	"path/filepath"

	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// FLUX.3 klein on Qualcomm's Hexagon NPU: an export of Core ML packages converted on the machine
// (flux3klein.PrepareQNN, model-recipes.yaml qualcomm.convert) of every size of models.yaml's
// npu.qualcomm; text to image only, as on the others.

func prepareFlux3QNN(e airole.PrepareEnv) (f airole.Files, err error) {
	m := e.Model
	as, err := flux2klein.NPUAspects(m, "qualcomm", "")
	if err != nil {
		return f, err
	}
	s := flux3klein.QNNSetup{Dir: filepath.Join(chat.ModelsDir(), "FLUX.3-klein"), Repo: e.Base.Repo, Name: e.Base.Name, Log: e.Log,
		QNNOptions: flux3klein.QNNOptions{Sizes: aspect.SizesOf(as),
			TextFormat: m.Settings[imagegen.SettingTextFormat], DitFormat: m.Settings[imagegen.SettingDitFormat]}}
	if chat.GGMLRecipeOf(e.Base) != nil && chat.GGMLHere() {
		// the text encoder and the DiT on ggml's graphs (qualcomm.ggml): its ggml-hexagon package,
		// the VAE the programs of the QNN package's export or of one converted here (the DiT's
		// programs never load, so they are not compiled)
		if g, ok := chat.GGMLPackageOf(e.Ctx, e.Base, e.Log); ok {
			qf, ok := chat.QNNPackageFiles(e, "image")
			if !ok || qf.Path("export") == "" {
				dir, err := flux3klein.PrepareQNN(chat.WithModel(e.Ctx, e.Base), s)
				if err != nil {
					return f, err
				}
				qf = airole.Files{}
				qf.Set("export", dir)
			}
			f = qf
			f.Set("ggml", g)
			f.SetValue("name", e.Base.Name)
			f.SetValue("backend", llm.BackendQNN)
			f.SetValue("recipe", chat.RecipeFingerprint(e.Base.Name, llm.BackendQNN)) // chat.GGMLRecordUsable
			return f, nil
		}
		logfOf(e.Log)("%s: no package for ggml's graphs on the HTP here or in the sources: its QNN programs", e.Base.Name)
	}
	dir, err := flux3klein.PrepareQNN(chat.WithModel(e.Ctx, e.Base), s)
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	f.SetValue("name", e.Base.Name) // chat.GGMLRecordUsable
	return f, nil
}
