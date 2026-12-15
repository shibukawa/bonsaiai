package engine

import (
	"path/filepath"

	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// Ming-Image on Qualcomm's Hexagon NPU: an export laid out as Apple's, of Core ML packages
// converted on the machine (ming.PrepareQNN, model-recipes.yaml qualcomm.convert), of every size
// and edit of models.yaml's npu.qualcomm; Ling's experts on the CPU.

func prepareMingQNN(e airole.PrepareEnv) (f airole.Files, err error) {
	m := e.Model
	as, err := flux2klein.NPUAspects(m, "qualcomm", "")
	if err != nil {
		return f, err
	}
	var edits [][2]int
	for _, a := range as {
		if _, ok := m.NPU["qualcomm"].Edits[a.Name]; ok {
			edits = append(edits, [2]int{a.Width, a.Height})
		}
	}
	s := ming.QNNSetup{Dir: filepath.Join(chat.ModelsDir(), "Ming-Image"), Repo: e.Base.Repo, Name: e.Base.Name, Log: e.Log,
		QNNOptions: ming.QNNOptions{Sizes: aspect.SizesOf(as), Edits: edits, DitFormat: m.Settings[imagegen.SettingDitFormat]}}
	if chat.GGMLRecipeOf(e.Base) != nil && chat.GGMLHere() {
		// the DiT on ggml's graphs (qualcomm.ggml): its ggml-hexagon package beside the export of
		// the QNN package, else one converted here (the DiT's programs of it never load)
		if g, ok := chat.GGMLPackageOf(e.Ctx, e.Base, e.Log); ok {
			var qf airole.Files
			if dir := ming.QNNExportHere(s); dir != "" {
				qf.Set("export", dir)
			} else if pf, ok := chat.QNNPackageFiles(e, "image"); ok && pf.Path("export") != "" {
				qf = pf
			} else {
				dir, err := ming.PrepareQNN(chat.WithModel(e.Ctx, e.Base), s)
				if err != nil {
					return f, err
				}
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
	dir, err := ming.PrepareQNN(chat.WithModel(e.Ctx, e.Base), s)
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	f.SetValue("name", e.Base.Name) // chat.GGMLRecordUsable
	return f, nil
}
