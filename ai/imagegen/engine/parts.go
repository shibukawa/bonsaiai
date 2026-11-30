package engine

import (
	"context"
	"path/filepath"

	"github.com/shibukawa/hwnpu/ai/imagegen"
	"github.com/shibukawa/hwnpu/internal/airole"
	"github.com/shibukawa/hwnpu/internal/chat"
)

// parts is the Parts of a generator's role (airole.Role.Parts): FLUX.2 klein's so far; the
// other families tell none yet (nil: the definitions' size stands).
func parts(edit bool) func(e airole.PrepareEnv) ([]airole.Part, error) {
	return func(e airole.PrepareEnv) ([]airole.Part, error) {
		fam := familyOf(e.Base)
		if dir := first(e.Model.Programs[imagegen.ProgramExport]); dir != "" {
			fam = exportFamily(dir)
		}
		if fam == famKlein {
			return partsKlein(e, edit)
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
