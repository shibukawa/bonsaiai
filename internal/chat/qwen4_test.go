package chat

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// Qwen4.Render writes what Qwen4-35B-A3B's encoder does. The expected prompts in
// testdata/qwen4_template.json were rendered by encoding_qwen4.py's
// Qwen4ChatEncoder.render_string (add_generation_prompt, the case's reasoning_effort).
func TestQwen4RenderMatchesEncoder(t *testing.T) {
	raw, err := os.ReadFile("testdata/qwen4_template.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Name     string    `json:"name"`
		Effort   string    `json:"effort"`
		Messages []Message `json:"messages"`
		Tools    []Tool    `json:"tools"`
		Want     string    `json:"want"`
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			got, thinking, err := Qwen4.Render(c.Messages, c.Tools, Options{Effort: c.Effort})
			if err != nil {
				t.Fatal(err)
			}
			if got != c.Want {
				t.Errorf("got\n%q\nwant\n%q", got, c.Want)
			}
			if want := !strings.HasSuffix(got, "</think>"); thinking != want {
				t.Errorf("thinking %v, want %v", thinking, want)
			}
		})
	}
}

func TestQwen4Effort(t *testing.T) {
	for _, c := range []struct {
		o    Options
		want string
	}{
		{Options{}, "high"}, {Options{Effort: "medium"}, "high"}, {Options{Effort: "xhigh"}, "xhigh"},
		{Options{Effort: "low", NoThink: true}, "low"}, {Options{Effort: "minimal"}, "off"},
		{Options{NoThink: true}, "off"}, {Options{Effort: "high", NoThink: true}, "off"},
	} {
		if got := qwen4Effort(c.o); got != c.want {
			t.Errorf("%+v: %s, want %s", c.o, got, c.want)
		}
	}
}

func TestQwen4Parse(t *testing.T) {
	call := "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
	a := Qwen4.Parse("Let me check.</think>Checking."+call+"<|im_end|>", true, nil, true)
	if a.Reasoning != "Let me check." || a.Content != "Checking." || len(a.ToolCalls) != 1 || a.ToolCalls[0].Function.Name != "get_weather" {
		t.Errorf("parsed %+v", a)
	}
	// the model may close its thinking at once (adaptive)
	if a := Qwen4.Parse("</think>Hi<|im_end|>", true, nil, true); a.Reasoning != "" || a.Content != "Hi" {
		t.Errorf("parsed %+v", a)
	}
}

// The n-gram table is found in the checkpoint derived from the release when config.json is the
// release's (the cache's original/).
func TestContextDir(t *testing.T) {
	root := t.TempDir()
	cache.SetRoot(root)
	t.Cleanup(func() { cache.SetRoot("") })
	orig := filepath.Join(root, "original", "Qwen", "Qwen4-35B-A3B")
	derived := filepath.Join(root, "derived", "Qwen", "Qwen4-35B-A3B@abc")
	for _, d := range []string{orig, derived} {
		os.MkdirAll(d, 0o755)
	}
	in := []llm.TokenInput{{Input: "ngram", Table: "ngram.safetensors"}}
	cfg := filepath.Join(orig, "config.json")
	if got := contextDir(cfg, in); got != orig {
		t.Errorf("without a table: %s, want config.json's directory", got)
	}
	os.WriteFile(filepath.Join(derived, "ngram.safetensors"), nil, 0o644)
	if got := contextDir(cfg, in); got != derived {
		t.Errorf("%s, want the derived checkpoint's %s", got, derived)
	}
	os.WriteFile(filepath.Join(orig, "ngram.safetensors"), nil, 0o644)
	if got := contextDir(cfg, in); got != orig {
		t.Errorf("%s, want config.json's directory first", got)
	}
}
