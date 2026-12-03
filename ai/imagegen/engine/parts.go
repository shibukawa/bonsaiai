package engine

import (
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	hcache "github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// parts is the Parts of a generator's role (airole.Role.Parts): FLUX.2 klein's, FLUX.3 klein's and
// Anima's on Apple's Neural Engine and AMD's NPU; Ming-Image tells none yet (nil: the definitions'
// size stands).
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

// partsFlux3 are the parts of FLUX.3 klein's Core AI export: the one models.yaml pins for its
// slot, else as a build names it, with "x2" when the DiT's tables are fitted to the activations'
// statistics, which Prepare fetches when a source has them; both names are looked for, the one
// with them first.
func partsFlux3(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		return chat.ExportParts(chat.WithModel(e.Ctx, e.Base), dir), nil
	}
	if e.NPU.AMD() {
		return partsFlux3AMD(e)
	}
	if e.NPU.Format != llm.BackendCoreAI {
		return nil, nil
	}
	ctx := chat.WithModel(e.Ctx, e.Base)
	s, err := flux3Setup(e)
	if err != nil {
		return nil, err
	}
	for _, stats := range []string{flux3klein.StatsFile, ""} {
		out, pinned, err := flux3klein.ExportPath(ctx, s, stats)
		if err != nil {
			return nil, err
		}
		if parts := chat.ExportParts(ctx, out); parts != nil {
			return parts, nil
		}
		if pinned {
			break // the pinned export in no source: converted here
		}
	}
	var files []chat.File
	for _, name := range flux3klein.Files {
		files = append(files, chat.File{Repo: e.Base.Repo, Name: name})
	}
	return chat.InputParts(ctx, files), nil
}

// partsAnima are the parts of Anima's export (Core AI or Core ML, as Prepare makes it; on AMD's
// NPU its IRON export, partsAnimaAMD).
func partsAnima(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		return chat.ExportParts(e.Ctx, dir), nil
	}
	cpu := e.NPU.CPU(m)
	if e.NPU.AMD() && !cpu {
		return partsAnimaAMD(e), nil
	}
	backend := e.NPU.Format
	if cpu {
		backend = llm.BackendCoreML
	}
	if backend == "" {
		return nil, nil
	}
	s, err := animaSetup(e, backend)
	if err != nil {
		return nil, err
	}
	out, err := anima.ExportPath(chat.WithModel(e.Ctx, e.Base), s)
	if err != nil {
		return nil, err
	}
	if parts := chat.ExportParts(e.Ctx, out); parts != nil {
		return parts, nil
	}
	// converted here: the files of the options a build converts with (the recipe's)
	o, err := anima.BuildOptions(s)
	if err != nil {
		return nil, err
	}
	var files []chat.File
	for _, f := range anima.Files(o) {
		files = append(files, chat.File{Repo: f.Repo, Name: f.Name})
	}
	return chat.InputParts(e.Ctx, files), nil
}

// partsKleinAMD are the parts of FLUX.2 klein's IRON export for AMD's NPU, of every size of
// models.yaml's npu.amd, as flux2klein.PrepareAMD finds it (chat.AMDExportParts); nil for an
// export the model names (nothing to download) or one no source has (made with IRON).
func partsKleinAMD(e airole.PrepareEnv) ([]airole.Part, error) {
	if first(e.Model.Programs[imagegen.ProgramExport]) != "" {
		return nil, nil
	}
	as, err := flux2klein.NPUAspects(e.Model, "amd", flux2klein.NPUGeneration("amd"))
	if err != nil {
		return nil, err
	}
	sizes := aspect.SizesOf(as)
	name := flux2klein.AMDExportName(e.Base.Name)
	draws := func(d string) bool { return slices.Contains(flux2klein.IronSizes(d), sizes[0]) }
	if parts := chat.AMDPinnedParts(e.Ctx, e.Base, name, draws); parts != nil { // models.yaml's pin: no recipe read
		return parts, nil
	}
	return chat.AMDExportParts(chat.WithModel(e.Ctx, e.Base), filepath.Join(chat.AMDRoot(), name), draws,
		chat.ExportKind(flux2klein.AMDTool), flux2klein.AMDRecipe(e.Base, sizes...), importedAMD(e.Base, name)), nil
}

// partsFlux3AMD is partsKleinAMD of FLUX.3 klein (flux3klein.PrepareAMD).
func partsFlux3AMD(e airole.PrepareEnv) ([]airole.Part, error) {
	as, err := flux2klein.NPUAspects(e.Model, "amd", flux2klein.NPUGeneration("amd"))
	if err != nil {
		return nil, err
	}
	sizes := aspect.SizesOf(as)
	name := flux3klein.AMDExportName(e.Base.Name)
	draws := func(d string) bool {
		return flux3klein.IsIronExport(d) && slices.Contains(flux3klein.IronSizes(d), sizes[0])
	}
	if parts := chat.AMDPinnedParts(e.Ctx, e.Base, name, draws); parts != nil { // models.yaml's pin: no recipe read
		return parts, nil
	}
	return chat.AMDExportParts(chat.WithModel(e.Ctx, e.Base), filepath.Join(chat.AMDRoot(), name), draws,
		chat.ExportKind(flux3klein.AMDTool), flux3klein.AMDRecipe(e.Base, sizes), importedAMD(e.Base, name)), nil
}

// partsAnimaAMD are the parts of Anima's IRON export for AMD's NPU, as aspectsAMD finds it: by
// its name alone (made by hand: chat.AMDNamed), here or in the sources.
func partsAnimaAMD(e airole.PrepareEnv) []airole.Part {
	name := strings.ToLower(e.Base.Name) + ".amd-npu2"
	draws := func(d string) bool { return isDir(d) && slices.Contains(anima.IronSizes(d), [2]int{1024, 1024}) }
	if parts := chat.AMDPinnedParts(e.Ctx, e.Base, name, draws); parts != nil { // models.yaml's pin: no recipe read
		return parts
	}
	return chat.AMDExportParts(e.Ctx, filepath.Join(chat.AMDRoot(), name), draws, "", nil, importedAMD(e.Base, name))
}

// importedAMD is the place of an export for AMD's NPU of m named name made by hand, which the
// PrepareAMDs and chat.AMDNamed look in after their recipe's.
func importedAMD(m chat.Model, name string) []chat.SharedRecipe {
	return []chat.SharedRecipe{{Kind: chat.ImportKind, Recipe: chat.ImportedRecipe(m, hcache.AMDTarget, name)}}
}
