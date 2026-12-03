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
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// The parts of the Core AI exports (Prepare's three) and their slots (chat.RegisterSlots): the
// text encoder's ("text") and the DiT's ("dit"), and the decoder's stages', of a slot of each
// way the recipe writes their operations (DACSlot: "dac", "dac/sin-native"). MOSS-SoundEffect
// v2.0 and its -lut8 are two models, each with its own pins, so the formats are in no slot.
const (
	PartText = "text"
	PartDit  = "dit"
	PartDAC  = "dac"
)

// DACSlot is the slot of the decoder's export whose programs write the operations as rewrites
// says (llm.Options.Rewrites, of DACOps): "dac" for none, else "dac/" and the rewrites as the
// export's name has them (recipe.Suffix): "dac/sin-native". The Neural Engine's architecture
// decides which a Mac takes (the recipe's rewrite rules), so its pins are by the way, not the
// chip: one export serves the M1, the M2 and the M3's h15s alike.
func DACSlot(rewrites map[string]string) string {
	if suffix := recipe.Suffix(rewrites, DACOps...); suffix != "" {
		return PartDAC + "/" + strings.TrimPrefix(suffix, "-")
	}
	return PartDAC
}

// buildExport is the Core AI export (llm.CoreAIExport's NAME) of part as a build names it: the
// text encoder's and the DiT's of their formats, the decoder's of the rewrites.
func buildExport(part, text, dit string, rewrites map[string]string) string {
	switch part {
	case PartText:
		return fmt.Sprintf("bonsaiai-%s-r%d-%s", PartText, Revision, text)
	case PartDit:
		return fmt.Sprintf("bonsaiai-%s-r%d-%s", PartDit, Revision, dit)
	}
	return fmt.Sprintf("bonsaiai-%s-r%d-fp16%s", PartDAC, DACRevision, recipe.Suffix(rewrites, DACOps...))
}

// Exports are the Core AI exports (llm.CoreAIExport's NAME) Prepare takes of s, by part (PartText,
// PartDit, PartDAC): those models.yaml pins for their slots where have reports the export here or
// in a source (nil: every one pinned), else as a build names them, of ExportFormats and the
// recipe's rewrites for s.Arch (this Mac's when ""). A format of the definitions' settings
// (s.TextFormat, s.DitFormat) asks for its part's export of that format, not the pinned one.
func Exports(ctx context.Context, s Setup, have func(export string) bool) (map[string]string, error) {
	rewrites, err := recipe.RewritesFor(s.Model, cmp.Or(s.Arch, chat.NPUArch()), s.Arch == "")
	if err != nil {
		return nil, err
	}
	text, dit := ExportFormats(s)
	out := map[string]string{}
	for part, slot := range map[string]string{PartText: PartText, PartDit: PartDit, PartDAC: DACSlot(rewrites)} {
		out[part] = buildExport(part, text, dit, rewrites)
		if part == PartText && s.TextFormat != "" || part == PartDit && s.DitFormat != "" {
			continue
		}
		if name, ok := pinnedExport(ctx, s, slot); ok && (have == nil || have(name)) {
			out[part] = name
		}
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
// parts it is in and their options, TextSplit and TextOptions) and the DiT's blocks a program
// holds. Of an export's build record (llm.Build, recorded by Prepare); of an export made before it
// held one, the text encoder's format in its name and the recipe's group (text, group).
func built(dir string, exports map[string]string, text string, group int) (string, int, error) {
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
		return "", 0, err
	}
	b, err = llm.ReadBuild(at(PartDit))
	if err != nil && !errors.Is(err, llm.ErrNoBuild) {
		return "", 0, err
	}
	if n, ok := b.Int("dit_group"); ok && n > 0 {
		if DitLayers%n != 0 {
			return "", 0, fmt.Errorf("sfx: %s: dit_group %d does not divide the DiT's %d blocks", exports[PartDit], n, DitLayers)
		}
		group = n
	}
	return text, group, nil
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
		for _, arch := range a.RewriteArchs() {
			rw := a.Rewrites(arch)
			out[DACSlot(rw)] = buildExport(PartDAC, text, dit, rw) + ".coreai"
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
// does not tell whose an export is), its format, the DiT's group and its context's format, the
// decoder's rewrites.
func recordBuild(export, part, slot, text, dit string, group int, rewrites map[string]string) error {
	return llm.AddBuild(export, func(b *llm.Build) {
		b.Slot = slot
		switch part {
		case PartText:
			b.SetConvert("format", text)
		case PartDit:
			b.SetConvert("format", dit)
			b.SetConvert("dit_group", group)
			b.Parts = map[string]llm.BuildPart{"dit-context": {Format: "fp16"}}
		default:
			b.SetConvert("format", "fp16")
			b.Rewrites = dacRewrites(rewrites)
		}
	})
}
