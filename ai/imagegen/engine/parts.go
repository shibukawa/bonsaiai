package engine

import (
	"github.com/shibukawa/hwnpu/internal/imagegen/anima"
	"github.com/shibukawa/hwnpu/internal/imagegen/flux3klein"
	"github.com/shibukawa/hwnpu/internal/llm"
	"path/filepath"

	"github.com/shibukawa/hwnpu/ai/imagegen"
	"github.com/shibukawa/hwnpu/internal/airole"
	"github.com/shibukawa/hwnpu/internal/chat"
)

// parts is the Parts of a generator's role (airole.Role.Parts): FLUX.2 klein's, FLUX.3 klein's and
// Anima's on Apple's Neural Engine; Ming-Image and AMD's exports tell none yet (nil: the
// definitions' size stands).
func parts(edit bool) func(e airole.PrepareEnv) ([]airole.Part, error) {
	return func(e airole.PrepareEnv) ([]airole.Part, error) {
		fam := familyOf(e.Base)
		if dir := first(e.Model.Programs[imagegen.ProgramExport]); dir != "" {
			fam = exportFamily(dir)
		}
		switch fam {
		case famKlein:
			return partsKlein(e, edit)
		case famFlux3:
			return partsFlux3(e)
		case famAnima:
			return partsAnima(e)
		}
		return nil, nil
	}
}

// partsFlux3 are the parts of FLUX.3 klein's Core AI export: its name has "x2" when the DiT's
// tables are fitted to the activations' statistics, which Prepare fetches when a source has
// them; both names are looked for, the one with them first.
func partsFlux3(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		return chat.ExportParts(chat.WithModel(e.Ctx, e.Base), dir), nil
	}
	if e.NPU.AMD() || e.NPU.Format != llm.BackendCoreAI {
		return nil, nil
	}
	ctx := chat.WithModel(e.Ctx, e.Base)
	dir := filepath.Join(chat.ModelsDir(), "FLUX.3-klein")
	o := flux3klein.ConvertOptions{TextFormat: m.Settings[imagegen.SettingTextFormat], DitFormat: m.Settings[imagegen.SettingDitFormat]}
	for _, stats := range []string{flux3klein.StatsFile, ""} {
		o.Stats = stats
		if parts := chat.ExportParts(ctx, filepath.Join(dir, flux3klein.ExportName(e.Base.Name, o))); parts != nil {
			return parts, nil
		}
	}
	var files []chat.File
	for _, name := range flux3klein.Files {
		files = append(files, chat.File{Repo: e.Base.Repo, Name: name})
	}
	return chat.InputParts(ctx, files), nil
}

// partsAnima are the parts of Anima's export (Core AI or Core ML, as Prepare makes it); AMD's
// tell none yet.
func partsAnima(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		return chat.ExportParts(e.Ctx, dir), nil
	}
	cpu := e.NPU.CPU(m)
	if e.NPU.AMD() && !cpu {
		return nil, nil
	}
	backend := e.NPU.Format
	if cpu {
		backend = llm.BackendCoreML
	}
	if backend == "" {
		return nil, nil
	}
	o, err := animaOptions(m, backend)
	if err != nil {
		return nil, err
	}
	out, o := anima.ExportPath(anima.Setup{Dir: filepath.Join(chat.ModelsDir(), "Anima"), ConvertOptions: o})
	if parts := chat.ExportParts(e.Ctx, out); parts != nil {
		return parts, nil
	}
	var files []chat.File
	for _, f := range anima.Files(o.Dit) {
		files = append(files, chat.File{Repo: f.Repo, Name: f.Name})
	}
	return chat.InputParts(e.Ctx, files), nil
}
