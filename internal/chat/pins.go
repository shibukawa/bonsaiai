package chat

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

func init() { cache.ExportStale = staleDefined }

// staleDefined reports whether the export at dir has an entry.json (it was fetched or made by
// bonsaiai) and is not the one the definitions want: stalePinned, or staleSource.
func staleDefined(dir string) bool {
	e, err := shared.ReadEntry(dir)
	if err != nil || e.Model == "" {
		return false
	}
	if e.Target == cache.AMDTarget {
		// AMD's NPU: an export models.yaml pins is the pinned bytes or stale, whatever the
		// recipe's version and key (a run reads no recipe, docs/design/self-contained-exports.md);
		// one it does not pin is stale only as staleSource says
		if pin, ok := PinOf(modelNamed(e.Model), e.Target, filepath.Base(dir)); ok {
			return !pinTakes(pin, e)
		}
	}
	return stalePinned(e, dir) || staleSource(e, dir)
}

// stalePinned reports whether entry e of the export at dir is not of the bytes models.yaml pins
// for it (by its entry's model and target, and its folder's name): an export of before a pin
// moved. An export made by hand (no entry.json), or one nothing pins, is not; nor is one whose pin
// is not taken (pinApplies: a pin of an earlier version, or of an earlier release of a model whose
// exports are keyed by its files), which would make every export of the new one stale.
func stalePinned(e shared.Entry, dir string) bool {
	m := modelNamed(e.Model)
	name := filepath.Base(dir)
	pin, ok := PinOf(m, e.Target, name)
	if !ok || !pinApplies(pin, m.Targets[e.Target], ImportedRecipe(m, e.Target, name)["data"]) {
		return false
	}
	return e.Digest() != pin.Digest || !FormatTaken(e)
}

// staleSource reports whether entry e of the export at dir, made by hand for AMD's NPU
// (ImportKind) of a model whose recipe keys its exports by its files (model-recipes.yaml
// amd.key: source), is of other files than those models.yaml gives the model now: the export of
// a release before (or of before the key held the files), fetched or made again for this one.
func staleSource(e shared.Entry, dir string) bool {
	if e.Kind != ImportKind {
		return false
	}
	want := ImportedRecipe(modelNamed(e.Model), e.Target, filepath.Base(dir))
	return want["data"] != "" && e.Recipe["data"] != want["data"]
}

var (
	pinFolder = regexp.MustCompile(`^v[0-9]+(-[0-9a-f]{8,64})?$`)
	pinDigest = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
)

// ParsePin reads a pin as models.yaml writes it: "FOLDER sha256:DIGEST", or a slot's
// "EXPORT/FOLDER sha256:DIGEST" (EXPORT the export's name, its folders below converted/MODEL/TARGET).
func ParsePin(s string) (Pin, error) {
	f := strings.Fields(s)
	bad := fmt.Errorf("%q is not [EXPORT/]FOLDER sha256:DIGEST (v0-1a2b3c4d sha256:<64 hex digits>)", s)
	if len(f) != 2 || !pinDigest.MatchString(strings.ToLower(f[1])) {
		return Pin{}, bad
	}
	p := Pin{At: f[0], Digest: strings.ToLower(f[1])}
	if i := strings.LastIndex(f[0], "/"); i >= 0 {
		p.Export, p.At = f[0][:i], f[0][i+1:]
		if !safeName(p.Export) || strings.HasPrefix(p.Export, "/") || strings.Contains(p.Export, "..") {
			return Pin{}, bad
		}
	}
	if !pinFolder.MatchString(p.At) {
		return Pin{}, bad
	}
	return p, nil
}

// toPins reads a model's exports: the pins by export, and those of slots (EXPORT/FOLDER) by slot
// (indexed by their export's name in the first too).
func toPins(raw map[string]map[string]string) (map[string]map[string]Pin, map[string]map[string]Pin, error) {
	out, slots := map[string]map[string]Pin{}, map[string]map[string]Pin{}
	for target, exports := range raw {
		if !safeName(target) || strings.Contains(target, "/") {
			return nil, nil, fmt.Errorf("%q is not a target", target)
		}
		for export, v := range exports {
			if !safeName(export) || strings.HasPrefix(export, "/") || strings.Contains(export, "..") {
				return nil, nil, fmt.Errorf("%s: %q is not an export's name", target, export)
			}
			if strings.TrimSpace(v) == "none" {
				continue // a file over another drops the pin
			}
			p, err := ParsePin(v)
			if err != nil {
				return nil, nil, fmt.Errorf("%s: %s: %w", target, export, err)
			}
			if out[target] == nil {
				out[target] = map[string]Pin{}
			}
			if p.Export == "" {
				out[target][export] = p
				continue
			}
			// a slot's: by the slot, and by its export's name as the others
			if slots[target] == nil {
				slots[target] = map[string]Pin{}
			}
			slots[target][export] = p
			out[target][p.Export] = p // Export kept: a slot's pin (pinApplies)
		}
	}
	return out, slots, nil
}

// SlotPin is the pin of model m's slot for target (a Core AI export's: llm.Build.Slot), if
// models.yaml has one: the export's name is the pin's Export.
func SlotPin(m Model, target, slot string) (Pin, bool) {
	p, ok := m.Slots[target][slot]
	return p, ok
}

// PinOf is the pin of model m's export for target ("" for any), if models.yaml has one.
func PinOf(m Model, target, export string) (Pin, bool) {
	if target == "" {
		target = "any"
	}
	p, ok := m.Pins[target][export]
	return p, ok
}

// PinOfEntry is the pin of the export an entry of the sources is a version of (by its model,
// target and folder converted/MODEL/TARGET/EXPORT/VERSION), if models.yaml has one.
func PinOfEntry(e shared.Entry) (Pin, bool) {
	return PinOf(modelNamed(e.Model), e.Target, exportOfPath(e.Path))
}

// exportOfPath is EXPORT of converted/MODEL/TARGET/EXPORT.../VERSION ("" for another path).
func exportOfPath(p string) string {
	parts := strings.Split(p, "/")
	if len(parts) < 5 || parts[0] != "converted" {
		return ""
	}
	return strings.Join(parts[3:len(parts)-1], "/")
}

// PinnedPath is the folder of a pinned export in a source.
func PinnedPath(model, target, export string, p Pin) string {
	if target == "" {
		target = "any"
	}
	return shared.EntryPath(model, target, export, p.At)
}
