package engine

import (
	"context"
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

// exportParts are the programs of the Core AI export at out, here or in a source (one part
// each, compiled at the first load, and one of its other files), nil when neither has it.
func exportParts(ctx context.Context, out string) []airole.Part {
	p := chat.PlanExport(ctx, out)
	if !p.Found {
		return nil
	}
	name := filepath.Base(out)
	var parts []airole.Part
	for _, prog := range p.Programs() {
		pt := airole.Part{Name: prog.Name, Of: name, Bytes: prog.Bytes, Here: p.Here, Functions: len(prog.Functions), Compile: prog.Name != ""}
		if prog.Name == "" {
			pt.Name = "other files"
		}
		parts = append(parts, pt)
	}
	return parts
}

// inputParts are the files a conversion reads (Input), with their sizes.
func inputParts(ctx context.Context, files []chat.File) []airole.Part {
	var parts []airole.Part
	for _, f := range chat.PlanFiles(ctx, files) {
		parts = append(parts, airole.Part{Name: f.Name, Of: f.Repo, Bytes: f.Size, Here: f.Here, Input: true})
	}
	return parts
}

// partsFlux3 are the parts of FLUX.3 klein's Core AI export: its name has "x2" when the DiT's
// tables are fitted to the activations' statistics, which Prepare fetches when a source has
// them; both names are looked for, the one with them first.
func partsFlux3(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		return exportParts(chat.WithModel(e.Ctx, e.Base), dir), nil
	}
	if e.NPU.AMD() || e.NPU.Format != llm.BackendCoreAI {
		return nil, nil
	}
	ctx := chat.WithModel(e.Ctx, e.Base)
	dir := filepath.Join(chat.ModelsDir(), "FLUX.3-klein")
	o := flux3klein.ConvertOptions{TextFormat: m.Settings[imagegen.SettingTextFormat], DitFormat: m.Settings[imagegen.SettingDitFormat]}
	for _, stats := range []string{flux3klein.StatsFile, ""} {
		o.Stats = stats
		if parts := exportParts(ctx, filepath.Join(dir, flux3klein.ExportName(e.Base.Name, o))); parts != nil {
			return parts, nil
		}
	}
	var files []chat.File
	for _, name := range flux3klein.Files {
		files = append(files, chat.File{Repo: e.Base.Repo, Name: name})
	}
	return inputParts(ctx, files), nil
}

// partsAnima are the parts of Anima's export (Core AI or Core ML, as Prepare makes it); AMD's
// tell none yet.
func partsAnima(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		return exportParts(e.Ctx, dir), nil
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
	if parts := exportParts(e.Ctx, out); parts != nil {
		return parts, nil
	}
	var files []chat.File
	for _, f := range anima.Files(o.Dit) {
		files = append(files, chat.File{Repo: f.Repo, Name: f.Name})
	}
	return inputParts(e.Ctx, files), nil
}
