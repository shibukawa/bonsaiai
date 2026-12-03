package music

// The Core AI exports of the music by slot (chat.RegisterSlots): the names a run takes from
// models.yaml's pins, else those a build gives them.

import (
	"cmp"
	"context"
	"fmt"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// The slots of the music's Core AI exports (chat.RegisterSlots): the language model's (the
// temporal and depth transformers), SpectroStream's decoder's and encoder's, MusicCoCa's text
// and music sides'.
const (
	SlotLM      = "lm"
	SlotDecoder = "decoder"
	SlotEncoder = "encoder"
	SlotText    = "text"
	SlotMusic   = "music"
)

// buildExports are the music's Core AI exports by slot (llm.CoreAIExport's NAME) as a build names
// them, the language model's in format.
func buildExports(format string) map[string]string {
	ss := func(kind string) string {
		return fmt.Sprintf("mrt2-spectrostream-%s-t%d-r%d-fp16", kind, DecodeFrames+decodeContext, ssRevision)
	}
	return map[string]string{
		SlotLM:      fmt.Sprintf("mrt2-small-r%d-%s", Revision, format),
		SlotDecoder: ss("decoder"),
		SlotEncoder: ss("encoder"),
		SlotText:    fmt.Sprintf("mrt2-musiccoca-text-r%d-fp16", musicCoCaRevision),
		SlotMusic:   fmt.Sprintf("mrt2-musiccoca-music-r%d-fp16", musicCoCaRevision),
	}
}

// ExportNames are the Core AI exports (llm.CoreAIExport's NAME) Prepare takes of s by slot: those
// models.yaml pins for the model ctx is for (else the one whose directory is s.Dir) where have
// reports the export here or in a source (nil: every one pinned), else as a build names them,
// the language model's in format() (Prepare's: s.Format, else the recipe's; called only for an
// export not pinned). A format of the definitions' settings (s.Format) asks for the language
// model's export of that format, not the pinned one.
func ExportNames(ctx context.Context, s Setup, format func() string, have func(export string) bool) map[string]string {
	names := map[string]string{}
	var built map[string]string
	for _, slot := range []string{SlotLM, SlotDecoder, SlotEncoder, SlotText, SlotMusic} {
		if slot != SlotLM || s.Format == "" {
			pinned, _ := chat.CoreAIStem(ctx, filepath.Join(s.Dir, "music"), slot, func() (string, error) { return "", nil })
			if pinned != "" && (have == nil || have(pinned)) {
				names[slot] = pinned
				continue
			}
		}
		if built == nil {
			built = buildExports(cmp.Or(format(), "lut8"))
		}
		names[slot] = built[slot]
	}
	return names
}

func init() {
	// the music's Core AI exports by slot, as a build names them in the recipe's format
	chat.RegisterSlots(chat.KindMusic, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		out := map[string]string{}
		for slot, name := range buildExports(cmp.Or(chat.RecipeValue(m.Name, m.Source(), llm.BackendCoreAI, "format"), "lut8")) {
			out[slot] = name + ".coreai"
		}
		// the language model's Core ML packages (the CPU's: an AMD machine's), of their format in
		// their names
		cpu := cmp.Or(chat.RecipeValue(m.Name, m.Source(), llm.BackendCoreML, "format"), "lut8")
		for _, role := range []string{"temporal", "depth"} {
			out[CPUSlot(role)] = fmt.Sprintf("mrt2-small-%s-r%d-%s.mlpackage", role, Revision, cpu)
		}
		// and the others', fp16 (no format of the recipe's in their names)
		for _, slot := range []string{SlotDecoder, SlotEncoder} {
			out[CPUSlot(slot)] = fmt.Sprintf("mrt2-small-%s-t%d-r%d-fp16.mlpackage", slot, DecodeFrames+decodeContext, ssRevision)
		}
		out[CPUSlot(SlotText)] = fmt.Sprintf("mrt2-musiccoca-text-r%d-fp16.mlpackage", musicCoCaRevision)
		out[CPUSlot(SlotMusic)] = fmt.Sprintf("mrt2-musiccoca-music-r%d-fp16.mlpackage", musicCoCaRevision)
		return out, nil
	})
}

// CPUSlot is the slot of the language model's Core ML package of role (temporal, depth: the
// CPU's, under models.yaml's exports.coreml), whose name has its format.
func CPUSlot(role string) string { return "cpu/" + role }

// pinnedPackage is the name (llm.ProgramPath's NAME) of the language model's Core ML package of
// role models.yaml pins for s's model (ctx's, else the definitions' of s.Name: CPUSlot), when it
// is here or in a source; ok false else.
func pinnedPackage(ctx context.Context, s Setup, role string) (string, bool) {
	m, ok := chat.ModelIn(ctx)
	if !ok {
		m, ok = chat.Lookup(s.Name)
	}
	if !ok {
		return "", false
	}
	export, ok := chat.PinnedExportFor(m, cache.CoreMLTarget, CPUSlot(role))
	if !ok || strings.Contains(export, "/") {
		return "", false
	}
	stem := strings.TrimSuffix(export, ".mlpackage")
	_, done, _ := llm.ProgramPath(s.Dir, stem, llm.BackendCoreML)
	if !llm.ProgramReady(ctx, s.Dir, stem, done, "") {
		return "", false
	}
	return stem, true
}
