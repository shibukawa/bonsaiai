package chat

// What a model's preparing will download and compile, known before it starts (ai.Plan's
// Item.Parts, airole.Role.Parts): read, never fetched nor converted. Kept apart from model.go,
// which is hashed as the chat models' conversion (internal/recipe CodeHash): what is planned
// changes no export.

import (
	"context"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/cache"

	"github.com/shibukawa/bonsaiai/internal/llm"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// ExportPlan is what a Core AI export is made of, as PlanExport finds it.
type ExportPlan struct {
	// Here: the export is whole on this machine (its NAME.done); Found: its entry was read, here
	// or in a source (Entry); neither: no source has it (it is converted, from the checkpoint).
	Here, Found bool
	Entry       shared.Entry
}

// PlanExport finds the Core AI export at export (a directory NAME.coreai) here, else its entry in
// the first source that has it, as llm.FetchExport would take it: one small read of entry.json
// a source, nothing downloaded. ctx names the model when the export's folder does not
// (WithModel), as for FetchExport.
func PlanExport(ctx context.Context, export string) ExportPlan {
	if llm.ExportDone(export + ".done") {
		e, err := shared.ReadEntry(export)
		if err != nil {
			// made here, without an entry.json: its files as they are
			e, err = hereEntry(export)
		}
		return ExportPlan{Here: true, Found: err == nil, Entry: e}
	}
	m, r := coreAIRecipe(ctx, export)
	if r == nil {
		return ExportPlan{}
	}
	return planAt(ctx, placeOf(CoreAIKind, m, r["target"], r["export"], r))
}

// ExportProgram is a program of an export (a directory NAME.aimodel, NAME.mlpackage or
// NAME.mlmodelc at its top) and its bytes; Name "" holds the export's other files (its tables,
// its tokenizer).
type ExportProgram struct {
	Name  string
	Bytes int64
	// Functions are its functions (a size of a picture: s1024x1024, an edit's: s1024x1024_refh1),
	// by their bonsaiai-io-FUNCTION.json; none for a program of one. Its first load compiles each:
	// FLUX.2 klein's dit_double_2 of 9 took half an hour on the M1, one of 1 seconds (2026-12-01).
	Functions []string
}

// Programs are the programs of an entry's files, in the order of the files, the other files
// last (when there are any). A language model's export loads its programs a package at a time
// (PKG.parts.json: the parts of one cache's program, llm.ReadManifest), so its .aimodel files
// count as the package whose name they start with (c262144-q8.attn.aimodel is c262144-q8's):
// a load's line names the package, not each file (2026-12-01). Programs that start with none
// (Qwen3's model.part1.aimodel …, whose functions are the packages') are shared: their bytes go
// to the packages evenly, which then load them.
func (p ExportPlan) Programs() []ExportProgram {
	var pkgs []string
	for _, f := range p.Entry.Files {
		if name, ok := strings.CutSuffix(f.Path, ".parts.json"); ok && !strings.Contains(name, "/") {
			pkgs = append(pkgs, name)
		}
	}
	// the longest name first: c2048-q64-last before c2048-q64
	slices.SortFunc(pkgs, func(a, b string) int { return len(b) - len(a) })
	var out []ExportProgram
	at := map[string]int{}
	var rest, shared int64
	for _, f := range p.Entry.Files {
		top, _, _ := strings.Cut(f.Path, "/")
		if path.Ext(top) == ".aimodel" && len(pkgs) > 0 {
			of := ""
			for _, pkg := range pkgs {
				if strings.HasPrefix(top, pkg+".") {
					of = pkg
					break
				}
			}
			if of == "" {
				shared += f.Size
				continue
			}
			top = of
		}
		if name, ok := strings.CutSuffix(top, ".parts.json"); ok && slices.Contains(pkgs, name) {
			top = name // the package's manifest is its part too
		}
		if slices.Contains(pkgs, top) {
			i, ok := at[top]
			if !ok {
				i = len(out)
				at[top] = i
				out = append(out, ExportProgram{Name: top})
			}
			out[i].Bytes += f.Size
			continue
		}
		switch path.Ext(top) {
		case ".aimodel", ".mlpackage", ".mlmodelc":
			i, ok := at[top]
			if !ok {
				i = len(out)
				at[top] = i
				out = append(out, ExportProgram{Name: top})
			}
			out[i].Bytes += f.Size
			if fn, ok := strings.CutPrefix(path.Base(f.Path), "bonsaiai-io-"); ok && path.Dir(f.Path) == top {
				out[i].Functions = append(out[i].Functions, strings.TrimSuffix(fn, ".json"))
			}
		default:
			rest += f.Size
		}
	}
	if n := int64(len(pkgs)); shared > 0 && n > 0 {
		for i := range out {
			if out[i].Name != "" && slices.Contains(pkgs, out[i].Name) {
				out[i].Bytes += shared / n
			}
		}
	}
	if rest > 0 {
		out = append(out, ExportProgram{Bytes: rest})
	}
	return out
}

// FileSize is a file of a repository and its size; Here says it is on this machine.
type FileSize struct {
	File
	Size int64 // 0 when not known
	Here bool
}

// PlanFiles are the sizes of files of repositories, as FetchFiles would download them: from
// this machine, the sources' lock or Hugging Face (a HEAD request), eight at a time; nothing
// downloaded.
func PlanFiles(ctx context.Context, files []File) []FileSize {
	out := make([]FileSize, len(files))
	_ = syncx.ForEachIndex(ctx, 8, len(files), func(ctx context.Context, i int) error {
		f := files[i]
		out[i].File = f
		if fi, err := os.Stat(f.Path()); err == nil {
			out[i].Size, out[i].Here = fi.Size(), true
			return nil
		}
		if n, ok := fileSize(ctx, f.Repo, f.Name); ok {
			out[i].Size = n
		}
		return nil
	})
	return out
}

// ExportParts are the parts of the Core AI export at out (airole.Role.Parts), here or in a
// source: a part each program (compiled at the first load, with its functions) and one of its
// other files; nil when neither has it. ctx names the model as for PlanExport.
func ExportParts(ctx context.Context, out string) []airole.Part {
	p := PlanExport(ctx, out)
	if !p.Found {
		return nil
	}
	name := filepath.Base(out)
	arch := hubArch()
	if airole.IsSizeName(name) {
		name = filepath.Base(filepath.Dir(out)) + "/" + name // a size of depth's export
	}
	var parts []airole.Part
	for _, prog := range p.Programs() {
		// named as its load bar names it (a size's vit.aimodel 504x504/vit.aimodel, the one
		// program model.aimodel of an export of llm.ProgramPath its export's name)
		pt := airole.Part{Name: airole.ProgramName(filepath.Join(out, prog.Name)), Of: name, Bytes: prog.Bytes, Here: p.Here, Functions: len(prog.Functions),
			FunctionNames: prog.Functions, Compile: prog.Name != ""}
		if prog.Name == "" {
			pt.Name = "other files"
			if s := filepath.Base(out); airole.IsSizeName(s) {
				pt.Name = s + "/other files"
			}
		}
		if pt.Compile && p.Here {
			// compiled already (Core AI's cache holds it): its load takes seconds (a model 19 of
			// 40 programs compiled counted the 40 in its time left, 2026-12-01)
			pt.Compiled = coreai.Compiled(filepath.Join(out, prog.Name))
		}
		if pt.Compile && !pt.Compiled {
			pt.Prebuilt = plannedPrebuilt(p, out, prog.Name, arch)
		}
		parts = append(parts, pt)
	}
	return parts
}

// plannedPrebuilt reports whether the program of the export at out (planned as p) would load
// from a prebuilt program for arch, as the backend takes them (coreai.Prebuilt): the export here
// says it takes them for arch (its build record, prebuiltTaken). The sources are not asked
// whether they hold it: an export's prebuilds are put with it. An export not here yet, or one of
// before its build record, is not (the estimate of a compile is the larger): no recipe is read
// to plan a run.
func plannedPrebuilt(p ExportPlan, out, program, arch string) bool {
	if arch == "" || program == "" || coreai.PrebuiltOff() || coreai.LeftToDevice(program) || p.Entry.Model == "" {
		return false
	}
	if _, err := buildOfProgram(out, program); err != nil {
		return false
	}
	return prebuiltTaken(out, program, arch, strings.EqualFold(strings.TrimSpace(os.Getenv(coreai.PrebuiltEnv)), "any"))
}

// InputParts are files a conversion reads (airole.Part.Input), with their sizes as PlanFiles
// finds them (0: not told).
func InputParts(ctx context.Context, files []File) []airole.Part {
	var parts []airole.Part
	for _, f := range PlanFiles(ctx, files) {
		parts = append(parts, airole.Part{Name: f.Name, Of: f.Repo, Bytes: f.Size, Here: f.Here, Input: true})
	}
	return parts
}

// AMDExportParts are the parts of the export for AMD's NPU at out (AMDRoot()/NAME.amd-npu2) as
// SharedExportOr, or AMDNamed for others alone, would take it, nothing fetched: one of its name
// here (cache.ExportRoots) that have takes, else its entry in the first source that has one at
// the place of kind and recipe, then of each of others (each place's pin of models.yaml first:
// fetchFromErr's order). A nil recipe looks at others alone. The export is one part, its
// download: a packed entry is one file (its Pack.Size), unpacked into the export. IRON's programs
// (its xclbins) are compiled when the export is made, and a load reads them as they are, so no
// part is Compile. nil when neither has it: made here with IRON, what that comes to is not known
// (the definitions' size stands).
func AMDExportParts(ctx context.Context, out string, have func(dir string) bool, kind string, recipe map[string]string, others []SharedRecipe) []airole.Part {
	name := filepath.Base(out)
	for _, r := range cache.ExportRoots() {
		// cache.FindExport's test, without touching it (a plan is no use)
		if d := filepath.Join(r, name); have(d) && !cache.ExportStale(d) {
			var n int64
			if e, err := shared.ReadEntry(d); err == nil {
				n = e.Bytes()
			}
			return []airole.Part{{Name: name, Of: name, Bytes: n, Here: true}}
		}
	}
	var places []place
	if recipe != nil {
		places = append(places, sharedPlace(kind, recipe, out))
	}
	for _, o := range others {
		places = append(places, sharedPlace(o.Kind, o.Recipe, out))
	}
	for _, q := range places {
		e, ok := planPlace(ctx, q)
		if !ok {
			continue
		}
		n := e.Bytes()
		if e.Pack != nil {
			n = e.Pack.Size
		}
		return []airole.Part{{Name: name, Of: name, Bytes: n}}
	}
	return nil
}

// planPlace is the entry fetchFromErr would fetch for p, read from the first source that has
// it: the pinned one, else the one at p's place, else (a published version none has yet) the
// same key with no version. It reports whether one was found.
func planPlace(ctx context.Context, p place) (shared.Entry, bool) {
	ss := shared.Sources()
	find := func(rel string, take func(shared.Entry) bool) (shared.Entry, bool) {
		for _, s := range ss {
			if e, err := shared.ReadEntryAt(ctx, s, rel); err == nil && take(e) {
				return e, true
			}
		}
		return shared.Entry{}, false
	}
	if p.pin != nil {
		if e, ok := find(p.pinned, p.takesPinned); ok {
			return e, true
		}
	}
	if e, ok := find(p.entry.Path, p.takes); ok {
		return e, true
	}
	if p.released() {
		return find(Unversioned(p.entry), func(e shared.Entry) bool { return e.Key == p.entry.Key })
	}
	return shared.Entry{}, false
}
