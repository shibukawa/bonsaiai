package sfx

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// The parts of the Core AI exports (Prepare's three) and their slots (chat.RegisterSlots): the
// text encoder's ("text") and the DiT's ("dit"), and the decoder's stages', of a slot of each
// architecture of the Neural Engine (DACSlot: "dac/h13g"), whose export is the one of the way the
// recipe writes their operations there: a run takes its architecture's pin, and never reads
// the recipe's rules. MOSS-SoundEffect v2.0 and its -lut8 are two models, each with its own pins,
// so the formats are in no slot.
const (
	PartText = "text"
	PartDit  = "dit"
	PartDAC  = "dac"
)

// DACSlot is the slot of the decoder's export a Mac of the Neural Engine's architecture arch
// (coreai-build's names: h13g, h15g, ...) takes: "dac/" and arch. The architectures whose
// programs write the operations the same way (the recipe's rewrites) take one export, which
// models pin pins for each of their slots.
func DACSlot(arch string) string { return PartDAC + "/" + arch }

// buildExport is the Core AI export (llm.CoreAIExport's NAME) of part as a build names it: the
// text encoder's and the DiT's of their formats, the decoder's of the rewrites.
func buildExport(part, text, dit string, rewrites map[string]string) string {
	switch part {
	case PartText:
		return fmt.Sprintf("bonsaiai-%s-r%d-%s", PartText, Revision, text)
	case PartDit:
		return fmt.Sprintf("bonsaiai-%s-r%d-%s", PartDit, DitRevision, dit)
	}
	return fmt.Sprintf("bonsaiai-%s-r%d-fp16%s", PartDAC, DACRevision, recipe.Suffix(rewrites, DACOps...))
}

// Slots are the slots of Prepare's Core AI exports of s, by part: the decoder's of s.Arch (this
// Mac's when "").
func Slots(s Setup) map[string]string {
	return map[string]string{PartText: PartText, PartDit: PartDit, PartDAC: DACSlot(cmp.Or(s.Arch, chat.NPUArch()))}
}

// buildValues are what a build of s's Core AI exports takes of the recipe (and the definitions'
// settings): the text encoder's and the DiT's formats (ExportFormats) and the rewrites of s.Arch
// (this Mac's when "", with the developers' rewrite items over them).
func buildValues(s Setup) (text, dit string, rewrites map[string]string, err error) {
	text, dit = ExportFormats(s)
	rewrites, err = recipe.RewritesFor(s.Model, cmp.Or(s.Arch, chat.NPUArch()), s.Arch == "")
	return text, dit, rewrites, err
}

// Exports are the Core AI exports (llm.CoreAIExport's NAME) Prepare takes of s, by part (PartText,
// PartDit, PartDAC): those models.yaml pins for their slots (Slots) where have reports the export
// here or in a source (nil: every one pinned), else as a build names them (buildValues: the
// recipe, read only then). A format of the definitions' settings (s.TextFormat, s.DitFormat)
// asks for its part's export of that format, not the pinned one; so do the developers' rewrite
// items (BONSAIAI_DEV=rewrite) the decoder's.
func Exports(ctx context.Context, s Setup, have func(export string) bool) (map[string]string, error) {
	out := map[string]string{}
	var built bool
	var text, dit string
	var rewrites map[string]string
	for part, slot := range Slots(s) {
		own := part == PartText && s.TextFormat != "" || part == PartDit && s.DitFormat != "" ||
			part == PartDAC && s.Arch == "" && devenv.Value("rewrite") != ""
		if !own {
			if name, ok := pinnedExport(ctx, s, slot); ok && (have == nil || have(name)) {
				out[part] = name
				continue
			}
		}
		if !built {
			var err error
			if text, dit, rewrites, err = buildValues(s); err != nil {
				return nil, err
			}
			built = true
		}
		out[part] = buildExport(part, text, dit, rewrites)
	}
	return out, nil
}

// pinnedExport is the name (without .coreai) of the Core AI export models.yaml pins for slot of
// the model ctx is for, else of s.Model (MOSS-SoundEffect v2.0 and its -lut8 share a directory,
// so the directory does not tell them apart); ok false when it pins none.
func pinnedExport(ctx context.Context, s Setup, slot string) (string, bool) {
	none := func() (string, error) { return "", nil }
	if name, _ := chat.CoreAIStem(ctx, "", slot, none); name != "" {
		return name, true
	}
	if m, ok := chat.Lookup(s.Model); ok && s.Model != "" {
		if name, ok := chat.PinnedExport(m, slot); ok && !strings.Contains(name, "/") {
			return strings.TrimSuffix(name, ".coreai"), true
		}
	}
	return "", false
}

// built is what Prepare reads of its Core AI exports to run them: the text encoder's format (the
// parts it is in and their options, TextSplit and TextOptions), the DiT's blocks a program holds
// and the lengths its programs' functions run over (Lengths; nil for an export of programs over
// Frames alone, DitRevision 1). Of an export's build record (llm.Build, recorded by Prepare); of
// an export made before it held one, the text encoder's format in its name, and the group of
// fallback (the recipe's: read only then).
func built(dir string, exports map[string]string, fallback func() (int, error)) (text string, group int, lengths []int, err error) {
	at := func(part string) string { e, _ := llm.CoreAIExport(dir, exports[part]); return e }
	b, err := llm.ReadBuild(at(PartText))
	switch {
	case err == nil && b.String("format") != "":
		text = b.String("format")
	case err == nil || errors.Is(err, llm.ErrNoBuild):
		if f, ok := strings.CutPrefix(exports[PartText], fmt.Sprintf("bonsaiai-%s-r%d-", PartText, Revision)); ok && f != "" {
			text = f
		}
	default:
		return "", 0, nil, err
	}
	if text == "" {
		return "", 0, nil, fmt.Errorf("sfx: %s says no text encoder's format", exports[PartText])
	}
	b, err = llm.ReadBuild(at(PartDit))
	if err != nil && !errors.Is(err, llm.ErrNoBuild) {
		return "", 0, nil, err
	}
	lengths = b.Ints("dit_frames")
	if n, ok := b.Int("dit_group"); ok && n > 0 {
		if DitLayers%n != 0 {
			return "", 0, nil, fmt.Errorf("sfx: %s: dit_group %d does not divide the DiT's %d blocks", exports[PartDit], n, DitLayers)
		}
		return text, n, lengths, nil
	}
	group, err = fallback()
	return text, group, lengths, err
}

func init() {
	// MOSS-SoundEffect's Core AI exports by slot, as a build names them: the text encoder's and
	// the DiT's of the recipe's formats, the decoder's of each way the recipe writes its
	// operations for some Neural Engine (recipe.RewriteArchs), on any chip
	chat.RegisterSlots(chat.KindSFX, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		s := Setup{Repo: m.Source(), Machine: m.Machine, Backend: llm.BackendCoreAI, Model: m.Name}
		text, dit := ExportFormats(s)
		f, err := recipe.Get()
		if err != nil {
			return nil, err
		}
		a := f.AppleOf(m.Name)
		out := map[string]string{
			PartText: buildExport(PartText, text, dit, nil) + ".coreai",
			PartDit:  buildExport(PartDit, text, dit, nil) + ".coreai",
		}
		// each architecture's slot, of the export of its rewrites (one export for several)
		for _, arch := range recipe.Archs {
			out[DACSlot(arch)] = buildExport(PartDAC, text, dit, a.Rewrites(arch)) + ".coreai"
		}
		return out, nil
	})
}

// dacRewrites are the rewrites of DACOps in rewrites, which the decoder's export records.
func dacRewrites(rewrites map[string]string) map[string]string {
	out := maps.Clone(rewrites)
	maps.DeleteFunc(out, func(op, _ string) bool { return !slices.Contains(DACOps, op) })
	if len(out) == 0 {
		return nil
	}
	return out
}

// recordBuild records in the Core AI export of part, made now for slot, what Prepare made it
// with (llm.AddBuild): its slot (MOSS-SoundEffect v2.0 and its -lut8 share a directory, which
// does not tell whose an export is), its format, the DiT's group, the lengths of its functions
// and its context's format, the decoder's rewrites.
func recordBuild(export, part, slot, text, dit string, group int, lengths []int, rewrites map[string]string) error {
	return llm.AddBuild(export, func(b *llm.Build) {
		b.Slot = slot
		switch part {
		case PartText:
			b.SetConvert("format", text)
		case PartDit:
			b.SetConvert("format", dit)
			b.SetConvert("dit_group", group)
			if len(lengths) > 0 {
				b.SetConvert("dit_frames", lengths)
			}
			b.Parts = map[string]llm.BuildPart{"dit-context": {Format: "fp16"}}
		default:
			b.SetConvert("format", "fp16")
			b.Rewrites = dacRewrites(rewrites)
		}
	})
}
