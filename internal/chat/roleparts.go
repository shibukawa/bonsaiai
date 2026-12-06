package chat

// The parts of what the roles other than chat prepare (airole.Role.Parts): a Core ML package, a
// program of llm.ProgramPath, an export for AMD's NPU, an export made here without an entry. Kept
// apart from parts.go, as it from model.go: read, never fetched nor converted (2026-12-01).

import (
	"context"
	"io/fs"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// planAt is the entry at place p in the first source that has it (its pin first), as fetchFrom
// would take it; not Found when none has.
func planAt(ctx context.Context, p place) ExportPlan {
	for _, s := range shared.Sources() {
		if p.pin != nil {
			if e, err := shared.ReadEntryAt(ctx, s, p.pinned); err == nil && p.takesPinned(e) {
				return ExportPlan{Found: true, Entry: e}
			}
		}
		if e, err := shared.ReadEntryAt(ctx, s, p.entry.Path); err == nil && p.takes(e) {
			return ExportPlan{Found: true, Entry: e}
		}
	}
	return ExportPlan{}
}

// hereEntry is an entry of the files under dir as they are (their paths and sizes, no digests),
// for an export made here that has no entry.json (one made before entries, or by hand).
func hereEntry(dir string) (shared.Entry, error) {
	var e shared.Entry
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		fi, err := d.Info()
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(dir, p)
		if err != nil {
			return err
		}
		e.Files = append(e.Files, shared.File{Path: filepath.ToSlash(rel), Size: fi.Size()})
		return nil
	})
	return e, err
}

// CoreMLParts are the parts of the Core ML package at pkg (NAME.mlpackage, CoreMLKind), here (its
// .done) or in a source: the package, compiled at its first load on the Neural Engine unless cpu
// (bonsaiai's own executor runs it as it is). nil when neither has it.
func CoreMLParts(ctx context.Context, pkg string, cpu bool) []airole.Part {
	name := filepath.Base(pkg)
	pt := airole.Part{Name: name, Of: name, Compile: !cpu}
	if llm.ExportDone(pkg + ".done") {
		pt.Here, pt.Bytes = true, llm.PartBytes(pkg)
		return []airole.Part{pt}
	}
	m, r := coreMLRecipe(ctx, pkg)
	if r == nil {
		return nil
	}
	p := planAt(ctx, placeOf(CoreMLKind, m, r["target"], r["export"], r))
	if !p.Found {
		return nil
	}
	pt.Bytes = downloadBytes(p.Entry)
	return []airole.Part{pt}
}

// ProgramParts are the parts of the program at program, as llm.ProgramPath names it: a Core AI
// export's (NAME.coreai/model.aimodel: ExportParts of NAME.coreai), a Core ML package's
// (NAME.mlpackage: CoreMLParts). nil for another (OpenVINO's, which the sources do not keep) or
// one neither here nor in a source.
func ProgramParts(ctx context.Context, program string, cpu bool) []airole.Part {
	switch filepath.Ext(program) {
	case ".mlpackage":
		return CoreMLParts(ctx, program, cpu)
	case ".aimodel":
		if export := filepath.Dir(program); filepath.Ext(export) == ".coreai" {
			return ExportParts(ctx, export)
		}
	}
	return nil
}

// AMDParts are the parts of the export for AMD's NPU at dir that SharedExport makes of kind and
// recipe (a first run's, PinnedRecipe), here or in a source: the export, downloaded whole; AMD's
// NPU runs its kernels as they are (nothing compiled at the first load). nil when neither has it.
func AMDParts(ctx context.Context, kind string, recipe map[string]string, dir string) []airole.Part {
	if isDirectory(dir) && !cache.ExportStale(dir) {
		return amdHere(dir)
	}
	if recipe == nil {
		return nil
	}
	return amdPlanned(planAt(ctx, sharedPlace(kind, recipe, dir)), dir)
}

// AMDNamedParts are the parts of the export for AMD's NPU of model m that AMDNamed takes: the
// first of names here (cache.ExportRoots), else in a source (made by hand, ImportKind). nil when
// neither has one.
func AMDNamedParts(ctx context.Context, m Model, names []string) []airole.Part {
	for _, n := range names {
		for _, root := range cache.ExportRoots() {
			if d := filepath.Join(root, n); isDirectory(d) && !cache.ExportStale(d) {
				return amdHere(d)
			}
		}
	}
	for _, n := range names {
		if parts := AMDPinnedParts(ctx, m, n, isDirectory); parts != nil {
			return parts
		}
	}
	for _, n := range names {
		out := filepath.Join(AMDRoot(), n)
		if parts := amdPlanned(planAt(ctx, sharedPlace(ImportKind, ImportedRecipe(m, cache.AMDTarget, n), out)), out); parts != nil {
			return parts
		}
	}
	return nil
}

// amdHere is the part of the export for AMD's NPU at dir, here.
func amdHere(dir string) []airole.Part {
	return []airole.Part{{Name: filepath.Base(dir), Of: filepath.Base(dir), Bytes: llm.PartBytes(dir), Here: true}}
}

// amdPlanned is the part of the export for AMD's NPU at dir that p found in a source.
func amdPlanned(p ExportPlan, dir string) []airole.Part {
	if !p.Found {
		return nil
	}
	pt := airole.Part{Name: filepath.Base(dir), Of: filepath.Base(dir)}
	pt.Bytes = downloadBytes(p.Entry)
	return []airole.Part{pt}
}

// downloadBytes is what fetching entry e downloads: its one file when it goes packed (Pack), else
// its files.
func downloadBytes(e shared.Entry) int64 {
	if e.Pack != nil {
		return e.Pack.Size
	}
	var n int64
	for _, f := range e.Files {
		n += f.Size
	}
	return n
}
