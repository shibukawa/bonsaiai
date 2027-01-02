package chat

import (
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	"github.com/shibukawa/bonsaiai/internal/recipe/recipetest"
)

// TestRecipeFormats: every model the converters of the chat architectures write (chat, decision,
// embedding, transcribe, and the speech of LFM3-Audio's TTS) has its formats in its recipe, for
// the Neural Engine and for Intel's NPU, so that none takes the architecture's fallback; the
// rules of formats some take ride along (gpt-oss's attention and head, Qwen3.6's head). The Hexagon
// NPU's is the recipe's qualcomm.convert for the models of LFM3, d1, gpt-oss-20b, Gemma 4 E2B,
// PLaMo 3 Translate, Qwen4-35B-A3B and FrogNano-4B (int8: the HTP's integer path; gpt-oss-20b's routers fp16)
// and of Cohere Transcribe 2 (int8 weights on fp16 activations: half the memory at fp16's text), else its
// GraphNPU's (fp16), none in a recipe; the draft there is 1 (no drafts) for Gemma 4 E2B and PLaMo 3
// Translate 0.8B and 2B, 8 for the 8B (its one program reads the prompts 8 tokens a call), 4 for
// FrogNano-4B (its multi-token prediction layer's 2 drafts and the token checked in 4 rows), the
// default for the others. A static embedding model is converted for none, nor
// Nemotron-Labs-Cascade-3-30B-A3B, which runs on ggml's graphs on Snapdragon alone (its recipe's
// qualcomm.ggml; no programs for the Neural Engine, Intel's NPU or QNN).
func TestRecipeFormats(t *testing.T) {
	kinds := []Kind{KindChat, KindDecision, KindEmbed, KindTranscribe, KindSpeech}
	n := 0
	for _, m := range Catalog {
		if !slices.Contains(kinds, m.Kind) || strings.HasPrefix(m.Family, "supertonic") || m.Static() ||
			m.Name == "Nemotron-Labs-Cascade-3-30B-A3B" {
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
		if strings.HasPrefix(m.Name, "LFM3-") || strings.HasPrefix(m.Name, "d1-") || m.Name == "gpt-oss-20b" || m.Name == "gemma-4-E2B-it" || strings.HasPrefix(m.Name, "plamo-3-translate-") ||
			m.Name == "Qwen4-35B-A3B" || m.Name == "FrogNano-4B" || m.Family == "cohere-transcribe" {
			want = "int8"
		}
		if got := RecipeValue(m.Name, m.Repo, llm.BackendQNN, "format"); got != want {
			t.Errorf("%s: %q for the Hexagon NPU, want %q", m.Name, got, want)
		}
		wantDraft := 8
		if m.Name == "gemma-4-E2B-it" || m.Name == "plamo-3-translate-0.8b" || m.Name == "plamo-3-translate-2b" {
			wantDraft = 1
		}
		if m.Name == "FrogNano-4B" {
			wantDraft = 4
		}
		if got := RecipeInt(m.Name, m.Repo, llm.BackendQNN, "draft", 8); got != wantDraft {
			t.Errorf("%s: draft %d for the Hexagon NPU, want %d", m.Name, got, wantDraft)
		}
		if got := RecipeInt(m.Name, m.Repo, llm.BackendCoreAI, "draft", 8); got != 8 {
			t.Errorf("%s: draft %d for the Neural Engine, want 8", m.Name, got)
		}
	}
	if n < 15 {
		t.Errorf("%d models checked: the kinds are not the catalog's", n)
	}
	if got, want := RecipeList("gpt-oss-20b", "", llm.BackendQNN, "format_for"), []string{"mlp.router=fp16"}; !slices.Equal(got, want) {
		t.Errorf("gpt-oss-20b: format_for %q for the Hexagon NPU, want %q", got, want)
	}
	for name, want := range map[string][]string{"gpt-oss-20b": {"self_attn=lut8r", "lm_head=lut6r"}, "Qwen4-35B-A3B": {"lm_head=lut6r"}} {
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
}

// TestCurrentRecipe: a store's record of a language model made under its recipe now is usable; one
// of before the recipe changed (Gemma 4 E2B's Hexagon NPU programs in fp16 before int8), or of
// before the record held it, is not; programs given by the definitions and AMD's exports (no
// backend) are left as they are.
func TestCurrentRecipe(t *testing.T) {
	rec := func(name, backend string) airole.Files {
		var f airole.Files
		f.SetValue("name", name)
		f.SetValue("backend", backend)
		f.SetValue("recipe", RecipeFingerprint(name, backend))
		return f
	}
	for _, b := range []string{llm.BackendQNN, llm.BackendCoreAI, llm.BackendIntel} {
		if err := CurrentRecipe(rec("gemma-4-E2B-it", b)); err != nil {
			t.Errorf("%s: %v", b, err)
		}
	}
	old := rec("gemma-4-E2B-it", llm.BackendQNN)
	delete(old.Values, "recipe")
	if CurrentRecipe(old) == nil {
		t.Error("a record without the recipe's fingerprint is usable")
	}
	given := old
	given.SetValue(ValueGiven, "true")
	if err := CurrentRecipe(given); err != nil {
		t.Errorf("programs given by the definitions: %v", err)
	}
	var amd airole.Files
	amd.SetValue("name", "gemma-4-E2B-it")
	if err := CurrentRecipe(amd); err != nil {
		t.Errorf("AMD's export: %v", err)
	}
	if RecipeFingerprint("gemma-4-E2B-it", llm.BackendQNN) == RecipeFingerprint("LFM3-1.7B", llm.BackendQNN) {
		t.Error("two models of other Qualcomm recipes have one fingerprint")
	}

	// the recipe changed after the record was made: its Hexagon NPU's format, then its drafts
	// (each merged over the recipe, recipe.File.Over)
	made := rec("gemma-4-E2B-it", llm.BackendQNN)
	f, err := recipe.Get()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { recipe.Set(nil) })
	for _, c := range []recipe.Convert{{"format": "fp16"}, {"draft": uint64(8)}} {
		m := f.Models["gemma-4-E2B-it"]
		q := *m.Qualcomm
		q.Convert = c
		m.Qualcomm = &q
		changed := f.Over(&recipe.File{Models: map[string]recipe.Model{"gemma-4-E2B-it": m}})
		recipe.Set(changed)
		if CurrentRecipe(made) == nil {
			t.Errorf("qualcomm.convert %v: the record of before is usable", c)
		}
		if err := CurrentRecipe(rec("gemma-4-E2B-it", llm.BackendQNN)); err != nil {
			t.Errorf("qualcomm.convert %v: a record made under it: %v", c, err)
		}
		if err := CurrentRecipe(rec("LFM3-1.7B", llm.BackendQNN)); err != nil {
			t.Errorf("qualcomm.convert %v of Gemma 4: LFM3-1.7B's record: %v", c, err)
		}
	}
}

// TestApplePinnedReadsNoRecipe: a chat model's record for the Neural Engine, of a model whose
// Core AI exports models.yaml pins, is made and checked from its pins, reading no recipe (a run
// of pinned exports reads none: docs/design/self-contained-exports.md); another pin makes the
// record of before not usable. A model of no pins for it still takes its recipe's fingerprint.
func TestApplePinnedReadsNoRecipe(t *testing.T) {
	const name = "LFM3-1.7B"
	if !ApplePinned(name, "", llm.BackendCoreAI) {
		t.Fatalf("%s pins no Core AI export", name)
	}
	var made airole.Files
	recipetest.NoReads(t, "a pinned model's record", func() {
		made.SetValue("name", name)
		made.SetValue("backend", llm.BackendCoreAI)
		made.SetValue("recipe", RecipeFingerprint(name, llm.BackendCoreAI))
		if err := CurrentRecipe(made); err != nil {
			t.Errorf("its own record: %v", err)
		}
	})
	if !strings.HasPrefix(made.Values["recipe"], "pins:") {
		t.Errorf("fingerprint %q is not its pins'", made.Values["recipe"])
	}
	if ApplePinned(name, "", llm.BackendQNN) || ApplePinned(name, "", llm.BackendIntel) {
		t.Error("the pins of the Neural Engine's taken for a graph NPU")
	}

	i := slices.IndexFunc(Catalog, func(m Model) bool { return m.Name == name })
	saved := Catalog[i]
	t.Cleanup(func() { Catalog[i] = saved })
	moved := map[string]map[string]Pin{CoreAITarget: {}}
	for slot, p := range saved.Slots[CoreAITarget] {
		p.Digest = "sha256:" + strings.Repeat("0", 64)
		moved[CoreAITarget][slot] = p
	}
	Catalog[i].Slots = moved
	if CurrentRecipe(made) == nil {
		t.Error("the record of before its pins moved is usable")
	}
}
