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
// NPU's is the recipe's qualcomm.convert for the models of LFM3 and LFM2-8B-A1B (int8: the HTP's
// integer path; the routers of LFM2-8B-A1B and gpt-oss-20b fp16), else its GraphNPU's (fp16), none in a recipe.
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
		want := ""
		if strings.HasPrefix(m.Name, "LFM3-") || strings.HasPrefix(m.Name, "d1-") || m.Name == "LFM2-8B-A1B" || m.Name == "gpt-oss-20b" {
			want = "int8"
		}
		if got := RecipeValue(m.Name, m.Repo, llm.BackendQNN, "format"); got != want {
			t.Errorf("%s: %q for the Hexagon NPU, want %q", m.Name, got, want)
		}
	}
	if n < 20 {
		t.Errorf("%d models checked: the kinds are not the catalog's", n)
	}
	if got, want := RecipeList("LFM2-8B-A1B", "", llm.BackendQNN, "format_for"), []string{"feed_forward.gate=fp16"}; !slices.Equal(got, want) {
		t.Errorf("LFM2-8B-A1B: format_for %q for the Hexagon NPU, want %q", got, want)
	}
	for name, want := range map[string][]string{"gpt-oss-20b": {"self_attn=lut8r", "lm_head=lut6r"}, "Qwen3.6-35B-A3B": {"lm_head=lut6r"}} {
		if got := RecipeList(name, "", llm.BackendCoreAI, "format_for"); !slices.Equal(got, want) {
			t.Errorf("%s: format_for %q, want %q", name, got, want)
		}
	}
	// the models of sound: MOSS's text encoder and DiT (16 GB's in fp16 and lut8, 8 GB's lut8
	// both, as sfx.Formats chose by the machine's memory), Magenta's transformers
	for _, c := range []struct{ model, backend, key, want string }{
		{"MOSS-SoundEffect-v2.0", llm.BackendCoreAI, "text_format", "fp16"},
		{"MOSS-SoundEffect-v2.0", llm.BackendCoreAI, "dit_format", "lut8"},
		{"MOSS-SoundEffect-v2.0", llm.BackendIntel, "dit_format", "int8"},
		{"MOSS-SoundEffect-v2.0-lut8", llm.BackendCoreAI, "text_format", "lut8"},
		{"MOSS-SoundEffect-v2.0-lut8", llm.BackendIntel, "text_format", "int8"},
		{"magenta-realtime-2-small", llm.BackendCoreML, "format", "lut8"},
		{"magenta-realtime-2-small", llm.BackendIntel, "format", "int8"},
	} {
		if got := RecipeValue(c.model, "", c.backend, c.key); got != c.want {
			t.Errorf("%s %s %s: %q, want %q", c.model, c.backend, c.key, got, c.want)
		}
	}
	if got := RecipeValue("Qwen3.5-2B", "", llm.BackendCoreAI, "mtp_format"); got != "lut6" {
		t.Errorf("Qwen3.5-2B: mtp_format %q", got)
	}
}
