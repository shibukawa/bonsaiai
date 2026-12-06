package engine

import (
	"cmp"
	"context"
	"image"
	"path/filepath"
	"slices"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// FLUX.2 klein on Qualcomm's Hexagon NPU: an export of Core ML packages converted on the machine
// (flux2klein.PrepareQNN, model-recipes.yaml qualcomm.convert) of every size of models.yaml's
// npu.qualcomm and every edit whose patches the DiT's rows hold (flux2klein.QNNEdits).

func prepareKleinQNN(e airole.PrepareEnv) (f airole.Files, err error) {
	m := e.Model
	as, err := flux2klein.NPUAspects(m, "qualcomm", "")
	if err != nil {
		return f, err
	}
	s := flux2klein.QNNSetup{Dir: filepath.Join(chat.ModelsDir(), "FLUX.2-klein"), Repo: e.Base.Repo, Name: e.Base.Name, Log: e.Log,
		QNNOptions: flux2klein.QNNOptions{Sizes: aspect.SizesOf(as),
			TextFormat: m.Settings[imagegen.SettingTextFormat], DitFormat: m.Settings[imagegen.SettingDitFormat]}}
	dir, err := flux2klein.PrepareQNN(chat.WithModel(e.Ctx, e.Base), s)
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	return f, nil
}

// partsKleinQNN are the parts a prepare downloads for the Hexagon NPU: the checkpoint's files
// the export is converted from.
func partsKleinQNN(e airole.PrepareEnv) ([]airole.Part, error) {
	ctx := chat.WithModel(e.Ctx, e.Base)
	files, err := chat.RepoFiles(ctx, e.Base.Name, "coreai")
	if err != nil {
		return nil, err
	}
	return chat.InputParts(ctx, files), nil
}

// qnnEdits orders the references of each size's edits (the export's, every one its rows hold) as
// a draw that names no size takes them: of the references' number, the one with the most of the
// picture's size (one of 1024 at 1024 x 1024, two of 512 beside it).
func qnnEdits(refs map[image.Point][][]int) {
	halves := func(divs []int) int {
		n := 0
		for _, d := range divs {
			if d > 1 {
				n++
			}
		}
		return n
	}
	for _, pats := range refs {
		slices.SortStableFunc(pats, func(a, b []int) int {
			return cmp.Or(cmp.Compare(len(a), len(b)), cmp.Compare(halves(a), halves(b)))
		})
	}
}

// openQNN opens the Hexagon NPU for FLUX.2 klein at its highest clocks while the model is open, as
// Anima's (a chat's default polls the RPC and leaves the clocks to the driver).
func openQNN(ctx context.Context, e airole.LoadEnv) (*bonsaiai.Device, error) {
	opts := []bonsaiai.Option{bonsaiai.WithBackend(llm.BackendQNN), placement(e), bonsaiai.WithPowerPolicy(bonsaiai.PowerPerformance)}
	if e.Cache != "" {
		opts = append(opts, bonsaiai.WithCacheDir(e.Cache))
	}
	return bonsaiai.Open(ctx, opts...)
}
