package engine

import (
	"path/filepath"

	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein"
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
	dir, err := flux3klein.PrepareQNN(chat.WithModel(e.Ctx, e.Base), s)
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	return f, nil
}
