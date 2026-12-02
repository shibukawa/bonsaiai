package chat

import (
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// TestRecipeFormats: every model the converters of the chat architectures write (chat, decision,
// embedding, transcribe, and the speech of LFM3-Audio's TTS) has its formats in its recipe, for
// the Neural Engine and for Intel's NPU, so that none takes the architecture's fallback; the
// rules of formats some take ride along (gpt-oss's attention and head, Qwen3.6's head). The Hexagon
// NPU's is its GraphNPU's (fp16), none in a recipe.
func TestRecipeFormats(t *testing.T) {
	kinds := []Kind{KindChat, KindDecision, KindEmbed, KindTranscribe, KindSpeech}
	n := 0
	for _, m := range Catalog {
		if !slices.Contains(kinds, m.Kind) || strings.HasPrefix(m.Family, "supertonic") {
			continue
		}
		n++
		for _, b := range []string{llm.BackendCoreAI, llm.BackendCoreML, llm.BackendIntel} {
			f := RecipeValue(m.Name, m.Repo, b, "format")
			if f == "" {
				t.Errorf("%s: no format in its recipe for %s", m.Name, b)
			}
			if b == llm.BackendIntel && strings.HasPrefix(f, "lut") {
				t.Errorf("%s: %s for Intel's NPU, which reads no lookup tables", m.Name, f)
			}
		}
		if RecipeValue(m.Name, m.Repo, "qnn", "format") != "" {
			t.Errorf("%s: a format for the Hexagon NPU", m.Name)
		}
	}
	if n < 20 {
		t.Errorf("%d models checked: the kinds are not the catalog's", n)
	}
	for name, want := range map[string][]string{"gpt-oss-20b": {"self_attn=lut8r", "lm_head=lut6r"}, "Qwen3.6-35B-A3B": {"lm_head=lut6r"}} {
		if got := RecipeList(name, "", llm.BackendCoreAI, "format_for"); !slices.Equal(got, want) {
			t.Errorf("%s: format_for %q, want %q", name, got, want)
		}
	}
	if got := RecipeValue("Qwen3.5-2B", "", llm.BackendCoreAI, "mtp_format"); got != "lut6" {
		t.Errorf("Qwen3.5-2B: mtp_format %q", got)
	}
}
