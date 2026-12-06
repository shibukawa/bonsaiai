package chat

import (
	"context"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/cache"
)

// Slots: what a Core AI export is for among its model's exports (docs/design/self-contained-exports.md).
//
// A model has several Core AI exports (its parts, the forms of chips and machines of more memory,
// the sizes of pictures), which a run told apart by their names, computed from the recipe (the
// format in the name). Instead each export has a slot, in terms a run computes from the
// definitions and the machine alone: "PART[/CHIP][/FORM][/SIZE]", e.g. "chat/M1/16g", "vit/504x504",
// "640x480", "text". models.yaml's exports.coreai pins each slot to its export (SLOT: EXPORT/vN
// sha256:...; bonsaiai-dev models pin), and a run takes the export's name from the pin
// (PinnedExport): the name, and the recipe values in it, are a build's alone. With no pin (a model
// in development, a format the definitions do not pin) the run builds: it computes the name from
// the recipe as before, and the export it makes records its slot (llm.Build.Slot).
//
// Each kind registers how its slots map to the names a build gives them (RegisterSlots): a run
// computes the slot keys as the same function does, without the recipe.

// SlotsFunc is the Core AI exports a run of model m takes on a Mac of chip (a chip of
// ExportChips, or "" for the others), by slot: the export's name relative to the folder that
// holds it (as converted/MODEL/coreai/EXPORT names it: yunet-r1-fp16-640x480.coreai,
// da3-small-v1.coreai/504x504). As a build computes them: it may read the recipes.
type SlotsFunc func(ctx context.Context, m Model, chip string) (map[string]string, error)

var (
	slotsMu    sync.Mutex
	slotsByKey = map[Kind][]SlotsFunc{}
)

// RegisterSlots adds a SlotsFunc of kind: a kind of several packages' models (speech: LFM3's TTS
// and Supertonic) has one of each, which gives nothing for a model not its package's.
func RegisterSlots(kind Kind, f SlotsFunc) {
	slotsMu.Lock()
	defer slotsMu.Unlock()
	slotsByKey[kind] = append(slotsByKey[kind], f)
}

// SlotsOf is model m's slots on a Mac of chip (its kind's SlotsFuncs together); nil when they
// give none.
func SlotsOf(ctx context.Context, m Model, chip string) (map[string]string, error) {
	slotsMu.Lock()
	fs := slices.Clone(slotsByKey[m.Kind])
	slotsMu.Unlock()
	var out map[string]string
	for _, f := range fs {
		slots, err := f(ctx, m, chip)
		if err != nil {
			return nil, err
		}
		if len(slots) > 0 && out == nil {
			out = map[string]string{}
		}
		maps.Copy(out, slots)
	}
	return out, nil
}

// PinnedExport is the name of the Core AI export models.yaml pins for model m's slot (SlotPin),
// ok false when it pins none: the run then builds (computes the name from the recipe).
func PinnedExport(m Model, slot string) (string, bool) {
	return PinnedExportFor(m, cache.CoreAITarget, slot)
}

// PinnedExportFor is PinnedExport for target: coreml for a model whose Macs run Core ML
// packages (apple.target coreml).
func PinnedExportFor(m Model, target, slot string) (string, bool) {
	p, ok := SlotPin(m, target, slot)
	if !ok {
		return "", false
	}
	return p.Export, true
}

// ExportName is the Core AI export a run of model m takes for slot: the pinned one
// (PinnedExport), else build(), the name a build computes from the recipe.
func ExportName(m Model, slot string, build func() (string, error)) (string, error) {
	if name, ok := PinnedExport(m, slot); ok {
		return name, nil
	}
	return build()
}

// slotOf is the slot of the Core AI export unit (a folder an export's mark marks: the export
// NAME.coreai, or a folder of it the sources hold on its own) of model m: the one its kind's
// slots give its name for any chip of ExportChips or the others. "" when none does.
func slotOf(m Model, unit string) string {
	name := exportName(unit)
	if name == "" {
		return ""
	}
	// a Core ML package the CPU runs in place of a Core AI export (YuNet's, SwiftF0's: the same
	// name but its extension) takes that export's slot, under its own target (exports.coreml)
	twin := ""
	if stem, ok := strings.CutSuffix(name, ".mlpackage"); ok {
		twin = stem + ".coreai"
	}
	ctx := WithModel(context.Background(), m)
	for _, want := range []string{name, twin} {
		if want == "" {
			continue
		}
		for _, chip := range append([]string{""}, ExportChips...) {
			slots, err := SlotsOf(ctx, m, chip)
			if err != nil {
				continue
			}
			for _, slot := range slices.Sorted(maps.Keys(slots)) {
				if slots[slot] == want {
					return slot
				}
			}
		}
	}
	return ""
}

// exportName is a Core AI export unit's name as the sources hold it: from its top folder
// NAME.coreai down (da3-small-v1.coreai/504x504).
func exportName(unit string) string {
	clean := filepath.Clean(unit)
	parts := strings.Split(filepath.ToSlash(clean), "/")
	for i, p := range parts {
		if ext := filepath.Ext(p); strings.EqualFold(ext, ".coreai") || strings.EqualFold(ext, ".mlpackage") {
			return strings.Join(parts[i:], "/")
		}
	}
	return ""
}

// CheckSlots reports a slot of model m that is not a slot's name. Several slots may be one
// export's (chips and forms whose runs take the same one): models pin pins each.
func CheckSlots(ctx context.Context, m Model) error {
	for _, chip := range append([]string{""}, ExportChips...) {
		slots, err := SlotsOf(ctx, m, chip)
		if err != nil {
			return err
		}
		for _, slot := range slices.Sorted(maps.Keys(slots)) {
			if !safeName(slot) {
				return fmt.Errorf("%s: %q is not a slot", m.Name, slot)
			}
		}
	}
	return nil
}

// CoreAIStem is the stem (llm.ProgramPath's NAME: the export's name without .coreai) of the Core
// AI export for slot of the model ctx is for (WithModel, else the one whose directory holds
// path, as ConvertOf finds it): the pinned export's (PinnedExport), else build's, the name a
// build computes from the recipe. For an export of one folder (NAME.coreai); a kind whose
// exports are folders of one (DA3's sizes) takes PinnedExport itself.
func CoreAIStem(ctx context.Context, path, slot string, build func() (string, error)) (string, error) {
	m, ok := ctx.Value(modelKey{}).(Model)
	if !ok && path != "" {
		m, _, ok = modelOfDir(path)
	}
	if ok {
		if name, pinned := PinnedExport(m, slot); pinned && !strings.Contains(name, "/") {
			return strings.TrimSuffix(name, ".coreai"), nil
		}
	}
	return build()
}

// ModelIn is the model ctx is for (WithModel), ok false when it is for none.
func ModelIn(ctx context.Context) (Model, bool) {
	m, ok := ctx.Value(modelKey{}).(Model)
	return m, ok
}

// RepoFile is the file of model m's repository of role, whose files: ROLE names one (YuNet's,
// SwiftF0's model: the ONNX file the code reads).
func RepoFile(m Model, role string) (string, error) {
	fs, err := m.FilesFor(role)
	if err != nil {
		return "", err
	}
	return fs[0], nil
}

// RepoFiles are the files of the repository of model name a conversion for target reads
// (models.yaml files: Model.FilesFor): of the model ctx is for (WithModel), else of the
// definitions' model of that name.
func RepoFiles(ctx context.Context, name, target string) ([]File, error) {
	m, ok := ModelIn(ctx)
	if !ok || m.Name != name {
		if m, ok = Lookup(name); !ok {
			return nil, fmt.Errorf("chat: %s is no model of the definitions (models.yaml files: the files a conversion reads)", name)
		}
	}
	names, err := m.FilesFor(target)
	if err != nil {
		return nil, err
	}
	out := make([]File, len(names))
	for i, n := range names {
		out[i] = File{Repo: m.Source(), Name: n}
	}
	return out, nil
}
