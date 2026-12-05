package chat

import (
	"context"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// CheckExports looks at every conversion of this machine's cache that has an entry.json (the
// Core AI exports and their sizes, the Core ML packages, the packs of experts, the derived
// checkpoints) and says whether this bonsaiai takes it as it is: the place its recipe gives now and
// that place's test (place.takes), as a fetch from the sources judges an entry, so the version,
// the lowering and the commit of the files it is made from all count. A run takes an export
// found here by its version alone (staleExport): one of an earlier lowering or commit is used
// until it is made again. With sources, an outdated one is looked for in the sources too
// (ExportState.InSources). Tables and tokenizers (named by what they hold) are not looked at.
func CheckExports(ctx context.Context, sources bool) ([]cache.ExportState, error) {
	var dirs []string
	for _, top := range []string{"models", "experts", "derived"} {
		root := cache.Sub(top)
		err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				if p == root {
					return fs.SkipDir
				}
				return nil
			}
			if d.IsDir() && exists(filepath.Join(p, shared.EntryFile)) {
				dirs = append(dirs, p)
				if isExportDir(p) && !hasSizes(p) {
					return fs.SkipDir // an export's own files: no entry further down
				}
			}
			if d.IsDir() && strings.Count(strings.TrimPrefix(p, root), string(filepath.Separator)) > 4 {
				return fs.SkipDir
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	// exports made here and never described (no source to put them in) are listed as unknown
	made, _ := filepath.Glob(filepath.Join(cache.Sub("models"), "*", "*.coreai"))
	for _, d := range made {
		if !exists(filepath.Join(d, shared.EntryFile)) && exists(doneFile(d)) && !slices.Contains(dirs, d) && !hasSizes(d) {
			dirs = append(dirs, d)
		}
	}
	slices.Sort(dirs)
	var out []cache.ExportState
	for _, d := range dirs {
		if s, ok := checkExport(ctx, d, sources); ok {
			out = append(out, s)
		}
	}
	return out, nil
}

// isExportDir reports whether p is a Core AI export or a Core ML package by its name.
func isExportDir(p string) bool {
	ext := strings.ToLower(filepath.Ext(p))
	return ext == ".coreai" || ext == ".mlpackage"
}

// hasSizes reports whether the export at p holds exports of sizes (WxH/ with their entries:
// Depth Anything 3's, MoGe-2's), which are looked at each.
func hasSizes(p string) bool {
	des, _ := os.ReadDir(p)
	for _, de := range des {
		if de.IsDir() && exists(filepath.Join(p, de.Name(), shared.EntryFile)) {
			return true
		}
	}
	return false
}

// checkExport is CheckExports of the conversion in dir; false when it is of a kind not looked
// at.
func checkExport(ctx context.Context, dir string, sources bool) (cache.ExportState, bool) {
	s := cache.ExportState{Path: dir, Bytes: treeBytes(dir)}
	e, err := shared.ReadEntry(dir)
	if err != nil {
		s.Kind, s.State, s.Why = CoreAIKind, cache.ExportUnknown, "made here, without an entry.json: not judged"
		if m, _, ok := modelOfDir(dir); ok {
			s.Model = m.Name
		}
		return s, true
	}
	s.Model, s.Kind, s.Have = e.Model, e.Kind, e.Version
	var p place
	switch e.Kind {
	case CoreAIKind:
		m, r := coreAIRecipe(WithModel(ctx, modelNamed(e.Model)), dir)
		if r == nil {
			return unknown(s, "its model or what it is made from is not known"), true
		}
		p = placeOf(CoreAIKind, m, r["target"], r["export"], r)
	case CoreMLKind:
		m, r := coreMLRecipe(WithModel(ctx, modelNamed(e.Model)), dir)
		if r == nil {
			return unknown(s, "its model or what it is made from is not known"), true
		}
		p = placeOf(CoreMLKind, m, r["target"], r["export"], r)
	case ExpertsKind, DerivedKind:
		repo := e.Recipe["source"]
		m := modelNamed(e.Model)
		var r map[string]string
		if e.Kind == ExpertsKind {
			r = expertsRecipe(ctx, m, repo, e.Recipe["derived"] != "")
		} else {
			r = derivedRecipe(ctx, m, repo)
		}
		if r == nil {
			return unknown(s, "the commit of what it is made from is not known"), true
		}
		p = sharedPlace(e.Kind, r, dir)
	default:
		return s, false // tables, tokenizers, exports for AMD's NPU: not looked at
	}
	if _, ok := Lookup(e.Model); !ok && e.Kind != ExpertsKind && e.Kind != DerivedKind {
		return unknown(s, "a model the definitions do not have"), true
	}
	s.Want = p.entry.Version
	if p.pin != nil {
		// pinned: the place is v0-HASH of the recipe (what is made here); the version is the
		// definitions'
		s.Want = modelNamed(e.Model).Targets[e.Target]
	}
	// of the key alone (a pin's place), an export of an earlier version is taken: a run fetches the
	// pinned one in its place (staleExport), and so it is outdated here
	if p.takes(e) && (p.takesPinned(e) || !staleExport(dir)) {
		s.State = cache.ExportCurrent
		return s, true
	}
	want := p.entry
	if p.pin != nil {
		want.Version = s.Want
	}
	s.State, s.Why = cache.ExportOutdated, entryDiff(e, want)
	if sources {
		for _, src := range shared.Sources() {
			if got, err := shared.ReadEntryAt(ctx, src, p.entry.Path); err == nil && p.takes(got) {
				s.InSources = true
				break
			}
		}
	}
	return s, true
}

func unknown(s cache.ExportState, why string) cache.ExportState {
	s.State, s.Why = cache.ExportUnknown, why
	return s
}

// entryDiff says how the entry e here differs from the one this bonsaiai wants: the version, then
// the recipe's values (the tools' hash left out, as place.takes leaves it).
func entryDiff(e, want shared.Entry) string {
	var diffs []string
	if e.Version != want.Version {
		diffs = append(diffs, fmt.Sprintf("version %d, not %d", e.Version, want.Version))
	}
	for _, k := range slices.Sorted(maps.Keys(want.Recipe)) {
		if k == "tools" || e.Recipe[k] == want.Recipe[k] {
			continue
		}
		have, w := e.Recipe[k], want.Recipe[k]
		if len(have) > 12 {
			have = have[:12]
		}
		if len(w) > 12 {
			w = w[:12]
		}
		diffs = append(diffs, fmt.Sprintf("%s %q, not %q", k, have, w))
	}
	for k := range e.Recipe {
		if _, ok := want.Recipe[k]; !ok && k != "tools" {
			diffs = append(diffs, fmt.Sprintf("%s no longer in the recipe", k))
		}
	}
	if len(diffs) == 0 && e.Kind != want.Kind {
		diffs = append(diffs, fmt.Sprintf("kind %s, not %s", e.Kind, want.Kind))
	}
	return strings.Join(diffs, "; ")
}

// treeBytes is what the files under dir hold.
func treeBytes(dir string) int64 {
	var n int64
	filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			if fi, err := d.Info(); err == nil {
				n += fi.Size()
			}
		}
		return nil
	})
	return n
}
