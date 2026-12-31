package chat

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

// NemotronH.Render writes what Nemotron-Labs-Cascade-3-30B-A3B's chat_template.jinja does. The
// expected prompts in testdata/nemotronh_template.json were rendered by transformers'
// apply_chat_template (tools/ref/template_golden.py --text-content with the release's
// chat_template.jinja and tokenizer).
func TestNemotronHRenderMatchesTemplate(t *testing.T) {
	raw, err := os.ReadFile("testdata/nemotronh_template.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Name     string    `json:"name"`
		NoThink  bool      `json:"no_think"`
		Messages []Message `json:"messages"`
		Tools    []Tool    `json:"tools"`
		Want     string    `json:"want"`
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			got, thinking, err := NemotronH.Render(c.Messages, c.Tools, Options{NoThink: c.NoThink})
			if err != nil {
				t.Fatal(err)
			}
			if got != c.Want {
				t.Errorf("got\n%s\nwant\n%s", got, c.Want)
			}
			if want := strings.HasSuffix(got, "<think>"); thinking != want {
				t.Errorf("thinking %v, want %v", thinking, want)
			}
		})
	}
}

func TestNemotronHParse(t *testing.T) {
	call := "<tool_call>\n<function=edit>\n<parameter=path>\na.go\n</parameter>\n<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>\n"
	for _, c := range []struct {
		name     string
		text     string
		thinking bool
		final    bool
		want     Answer
		args     []string
	}{
		{name: "thinking so far", text: "Let me see\n", thinking: true, want: Answer{Reasoning: "Let me see\n", Thinking: true}},
		{name: "thought and answer", text: "Hmm.\n</think>\nHi<|im_end|>", thinking: true, final: true, want: Answer{Reasoning: "Hmm.", Content: "Hi"}},
		{name: "without thinking", text: "Hi<|im_end|>", final: true, want: Answer{Content: "Hi"}},
		{name: "call", text: "Edit it.</think>Editing.\n" + call + "<|im_end|>", thinking: true, final: true,
			want: Answer{Reasoning: "Edit it.", Content: "Editing.", Calling: true}, args: []string{`{"path":"a.go","count":3}`}},
		{name: "call in unclosed thinking", text: "Edit it.\n" + call + "<|im_end|>", thinking: true, final: true,
			want: Answer{Reasoning: "Edit it.", Calling: true}, args: []string{`{"path":"a.go","count":3}`}},
	} {
		t.Run(c.name, func(t *testing.T) {
			a := NemotronH.Parse(c.text, c.thinking, nil, c.final)
			var args []string
			for _, tc := range a.ToolCalls {
				args = append(args, tc.Function.Arguments)
			}
			if a.Reasoning != c.want.Reasoning || a.Content != c.want.Content || a.Thinking != c.want.Thinking || (len(a.ToolCalls) > 0) != c.want.Calling {
				t.Errorf("got %+v", a)
			}
			if strings.Join(args, "|") != strings.Join(c.args, "|") {
				t.Errorf("arguments %v, want %v", args, c.args)
			}
		})
	}
}
