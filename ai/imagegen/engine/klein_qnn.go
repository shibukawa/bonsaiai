package engine

import (
	"cmp"
	"context"
	"image"
	"maps"
	"path/filepath"
	"slices"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// FLUX.2 klein on Qualcomm's Hexagon NPU: an export of Core ML packages converted on the machine
// (flux2klein.PrepareQNN, model-recipes.yaml qualcomm.convert) of every size of models.yaml's
// npu.qualcomm and every edit whose patches the DiT's rows hold (flux2klein.QNNEdits).

func prepareKleinQNN(e airole.PrepareEnv, edit bool) (f airole.Files, err error) {
	m := e.Model
	as, err := flux2klein.NPUAspects(m, "qualcomm", "")
	if err != nil {
		return f, err
	}
	s := flux2klein.QNNSetup{Dir: filepath.Join(chat.ModelsDir(), "FLUX.2-klein"), Repo: e.Base.Repo, Name: e.Base.Name, Log: e.Log,
		QNNOptions: flux2klein.QNNOptions{Sizes: aspect.SizesOf(as),
			TextFormat: m.Settings[imagegen.SettingTextFormat], DitFormat: m.Settings[imagegen.SettingDitFormat]}}
	if chat.GGMLRecipeOf(e.Base) != nil && chat.GGMLHere() {
		// the text encoder and the DiT on ggml's graphs (qualcomm.ggml): its ggml-hexagon package,
		// the VAE the programs of the export converted here already or of the model's QNN package
		// (nothing compiled here for them); without the ggml package, QNN's alone
		var qf airole.Files
		if dir := flux2klein.QNNExportHere(s); dir != "" {
			qf.Set("export", dir)
		} else if pf, ok := chat.QNNPackageFiles(e, kleinRole(edit)); ok && pf.Path("export") != "" {
			qf = pf
		}
		if qf.Path("export") != "" {
			if g, ok := chat.GGMLPackageOf(e.Ctx, e.Base, e.Log); ok {
				f = qf
				f.Set("ggml", g)
				f.SetValue("name", e.Base.Name)
				f.SetValue("backend", llm.BackendQNN)
				f.SetValue("recipe", chat.RecipeFingerprint(e.Base.Name, llm.BackendQNN)) // chat.GGMLRecordUsable
				return f, nil
			}
			logfOf(e.Log)("%s: no package for ggml's graphs on the HTP here or in the sources: its QNN programs", e.Base.Name)
			qf.SetValue("name", e.Base.Name)
			return qf, nil
		}
	}
	dir, err := flux2klein.PrepareQNN(chat.WithModel(e.Ctx, e.Base), s)
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	f.SetValue("name", e.Base.Name) // chat.GGMLRecordUsable
	return f, nil
}

// kleinRole is the role that prepares FLUX.2 klein's edits or its text to image.
func kleinRole(edit bool) string {
	if edit {
		return "image-edit"
	}
	return "image"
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

// qnnExport reports whether dir is an export for the Hexagon NPU (FLUX.2 klein's, Anima's, FLUX.3
// klein's or Ming-Image's).
func qnnExport(dir string) bool {
	if m, err := flux2klein.ReadProgramManifest(dir); err == nil {
		return m.Backend == llm.BackendQNN
	}
	if m, err := anima.ReadProgramManifest(dir); err == nil {
		return m.Backend == llm.BackendQNN
	}
	if m, err := flux3klein.ReadProgramManifest(dir); err == nil {
		return m.Backend == llm.BackendQNN
	}
	if _, qnn, err := ming.ReadQNNInfo(filepath.Join(dir, ming.ImageDir)); err == nil {
		return qnn
	}
	return false
}

// usableImage is currentExport, then chat.GGMLRecordUsable: an export of FLUX.2 klein or Anima for
// the Hexagon NPU (the programs QNN lowers) counted as its QNN programs, not as an export given by
// hand, so that a record of them moves to ggml's graphs where its recipe runs them there.
func usableImage(f airole.Files) error {
	if err := currentExport(f); err != nil || f.Values[valueGiven] != "" {
		return err
	}
	if dir := f.Path("export"); dir != "" && qnnExport(dir) {
		f.Paths = maps.Clone(f.Paths)
		delete(f.Paths, "export")
	}
	return chat.GGMLRecordUsable(f)
}

// prepareAnimaGGML is Anima's prepare on the Hexagon NPU with its DiT on ggml's graphs
// (qualcomm.ggml): its ggml-hexagon package and the export of the text encoder's and the VAE's
// programs, the QNN package's or else one converted here (s: the DiT's programs never load, so
// they are not compiled); false where it runs on QNN alone (no recipe, no ggml here).
func prepareAnimaGGML(e airole.PrepareEnv, s anima.Setup) (airole.Files, bool, error) {
	var f airole.Files
	if chat.GGMLRecipeOf(e.Base) == nil || !chat.GGMLHere() {
		return f, false, nil
	}
	g, ok := chat.GGMLPackageOf(e.Ctx, e.Base, e.Log)
	if !ok {
		logfOf(e.Log)("%s: no package for ggml's graphs on the HTP here or in the sources: its QNN programs", e.Base.Name)
		return f, false, nil
	}
	qf, ok := chat.QNNPackageFiles(e, "image")
	if !ok || qf.Path("export") == "" {
		dir, err := anima.Prepare(chat.WithModel(e.Ctx, e.Base), s)
		if err != nil {
			return f, false, err
		}
		qf = airole.Files{}
		qf.Set("export", dir)
	}
	f = qf
	f.Set("ggml", g)
	f.SetValue("name", e.Base.Name)
	f.SetValue("backend", llm.BackendQNN)
	f.SetValue("recipe", chat.RecipeFingerprint(e.Base.Name, llm.BackendQNN)) // chat.GGMLRecordUsable
	return f, true, nil
}
