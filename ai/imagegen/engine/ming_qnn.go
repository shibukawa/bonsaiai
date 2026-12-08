package engine

import (
	"path/filepath"

	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming"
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
	dir, err := ming.PrepareQNN(chat.WithModel(e.Ctx, e.Base), s)
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	return f, nil
}
