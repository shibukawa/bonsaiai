package chat

import (
	"strings"
	"testing"
)

// A prompt given as it is begins as Render's prompts do (Begin): with the model's beginning of
// sequence, and with nothing for a format that writes none.
func TestBegin(t *testing.T) {
	for name, tpl := range map[string]Template{"LFM3": LFM3, "LFM2": LFM2, "Gemma4": Gemma4, "Plamo3": Plamo3,
		"Qwen3": Qwen3, "Qwen25": Qwen25, "Qwen35": Qwen35, "Qwen36": Qwen36, "GptOss": GptOss, "Ouro": Ouro} {
		p, _, err := tpl.Render([]Message{{Role: "user", Content: Content{Text: "hi"}}}, nil, Options{})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		b := Begin(tpl)
		if !strings.HasPrefix(p, b) {
			t.Errorf("%s: Render's prompt %q does not begin with %q", name, p[:min(len(p), 40)], b)
		}
		if b == "" && (strings.HasPrefix(p, "<bos>") || strings.HasPrefix(p, "<|startoftext|>")) {
			t.Errorf("%s: Begin is empty but Render writes %q", name, p[:min(len(p), 20)])
		}
	}
}
