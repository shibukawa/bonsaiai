package chat

// The exports for AMD's NPU that models.yaml pins, found and fetched without the recipes
// (docs/design/self-contained-exports.md): a run takes the export by its name and the pin's
// folder and digest, and reads what it is from the export itself (its manifest, model.json).
// model-recipes.yaml is read only when no source has the pinned export and it is made here (the
// callers' build path: their recipes, keys and IRON).

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// pinTakes reports whether entry e is the export pin pins: its digest, of a form this bonsaiai
// reads (FormatTaken).
func pinTakes(pin Pin, e shared.Entry) bool {
	return e.Digest() == pin.Digest && FormatTaken(e)
}

// AMDPinned is the export for AMD's NPU named name of model m that models.yaml pins
// (exports.amd-xdna2): here (cache.ExportRoots, a directory have takes and not stale: of the
// pinned bytes, or made by hand), else fetched from the first source that has the pinned folder
// into AMDRoot. It reads no recipe. "" with a nil error when m pins no export of that name, no
// source has it, or the pinned one is not one have takes (of other sizes): the caller then makes
// it as its recipe says.
func AMDPinned(ctx context.Context, m Model, name string, have func(dir string) bool, log io.Writer) (string, error) {
	pin, ok := PinOf(m, cache.AMDTarget, name)
	if !ok || !pinOfVersion(m, pin) {
		return "", nil
	}
	if log == nil {
		log = io.Discard
	}
	if d := cache.FindExport(name, have); d != "" {
		return d, nil
	}
	ss := shared.Sources()
	if len(ss) == 0 {
		return "", nil
	}
	out := filepath.Join(AMDRoot(), name)
	unlock, err := cache.Lock(ctx, out+":layers", "the export "+name, log)
	if err != nil {
		return "", err
	}
	defer unlock()
	if e, err := shared.ReadEntry(out); err == nil && pinTakes(pin, e) {
		if have(out) {
			return out, nil // another process fetched it meanwhile
		}
		return "", nil // the pinned export does not hold what the caller needs (a size of its own)
	}
	shared.ExportSeen(ctx, out) // a prepare learns its parts from it (store.WithExportSeen)
	rel := PinnedPath(m.Name, cache.AMDTarget, name, pin)
	i, err := shared.FetchEntry(ctx, ss, rel, func(e shared.Entry) bool { return pinTakes(pin, e) }, out, log)
	if err != nil {
		if errors.Is(err, cache.ErrNoRoom) || errors.Is(err, shared.ErrHubRefused) {
			return "", err
		}
		fmt.Fprintf(log, "%s: the pinned %s (%s) is in no source: %v\n", name, pin.At, short(pin.Digest), err)
		return "", nil
	}
	for _, s := range ss[:i] {
		if s.Writeback {
			shared.PutLater(s, out)
		}
	}
	os.WriteFile(out+".done", nil, 0o644)
	if !have(out) {
		fmt.Fprintf(log, "%s: the pinned %s does not hold what is asked for\n", name, pin.At)
		return "", nil
	}
	return out, nil
}

// AMDPinnedParts are the parts of the export AMDPinned takes, for a prepare's plan: here, else
// the pinned entry of the first source that has it (its download: one file when packed). nil
// when m pins no export of that name or no source has it.
func AMDPinnedParts(ctx context.Context, m Model, name string, have func(dir string) bool) []airole.Part {
	pin, ok := PinOf(m, cache.AMDTarget, name)
	if !ok || !pinOfVersion(m, pin) {
		return nil
	}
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
	rel := PinnedPath(m.Name, cache.AMDTarget, name, pin)
	for _, s := range shared.Sources() {
		if e, err := shared.ReadEntryAt(ctx, s, rel); err == nil && pinTakes(pin, e) {
			return []airole.Part{{Name: name, Of: name, Bytes: downloadBytes(e)}}
		}
	}
	return nil
}

// pinOfVersion reports whether pin is of the version of AMD's exports m's definitions give
// (Targets, the recipe's on a machine that builds), or m's definitions give none (a run that reads
// no recipe takes the pin whatever its folder). A pin of another version is passed by: the export
// of the version is made (a builder raising it) or fetched as the recipe says.
func pinOfVersion(m Model, pin Pin) bool {
	v := m.Targets[cache.AMDTarget]
	return v == 0 || pin.OfVersion(v)
}

// AMDRunName is the name of the export for AMD's NPU that model m (as its machine runs it:
// Model.On) runs of those models.yaml pins: its export (models.yaml export.amd-xdna2, of the model
// or of its variant), else its only pinned one; "" when it pins none, or several and names none.
func AMDRunName(m Model) string {
	if n := m.RunExports[cache.AMDTarget]; n != "" {
		return n
	}
	pins := m.Pins[cache.AMDTarget]
	if len(pins) != 1 {
		return ""
	}
	for n := range pins {
		return n
	}
	return ""
}

// HasAMDForm reports whether model m has a form for AMD's NPU that a run takes or makes:
// a pinned export (AMDRunName), or a recipe of iron_export_lm.py (AMDExport) to make one.
func HasAMDForm(m Model) bool {
	return AMDRunName(m) != "" || len(m.AMDExport) > 0
}

// pinnedNames are the names of the exports for AMD's NPU model m pins, sorted.
func pinnedNames(m Model) []string {
	var out []string
	for n := range m.Pins[cache.AMDTarget] {
		out = append(out, n)
	}
	slices.Sort(out)
	return out
}
