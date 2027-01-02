package chat

import (
	"encoding/json"
	"os"
	"testing"
)

// NemotronH.Render writes what Nemotron-Labs-Cascade-3-30B-A3B's chat_template.jinja does
// (testdata/nemotronh_template.json: tools/ref/template_golden.py --text-content with the
// release's directory), with the template's defaults (truncate_history_thinking false): the
// thinking of every assistant message is kept, so keep_thinking makes no difference.
func TestNemotronHRenderMatchesTemplate(t *testing.T) {
	raw, err := os.ReadFile("testdata/nemotronh_template.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Name         string    `json:"name"`
		NoThink      bool      `json:"no_think"`
		KeepThinking bool      `json:"keep_thinking"`
		Messages     []Message `json:"messages"`
		Tools        []Tool    `json:"tools"`
		Want         string    `json:"want"`
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			got, thinking, err := NemotronH.Render(c.Messages, c.Tools, Options{NoThink: c.NoThink, KeepThinking: c.KeepThinking})
			if err != nil {
				t.Fatal(err)
			}
			if got != c.Want {
				t.Errorf("got\n%s\nwant\n%s", got, c.Want)
			}
			if thinking == c.NoThink {
				t.Errorf("thinking %v with no_think %v", thinking, c.NoThink)
			}
		})
	}
	if tp, err := TemplateFor("nemotron_h"); err != nil || tp != NemotronH {
		t.Errorf("TemplateFor(nemotron_h) = %v, %v", tp, err)
	}
}

// An answer after the prompt (which ends in <think>): the thinking up to </think>, then the
// content and a tool call in the XML form.
func TestNemotronHParse(t *testing.T) {
	var tools []Tool
	if err := json.Unmarshal([]byte(`[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]`), &tools); err != nil {
		t.Fatal(err)
	}
	a := NemotronH.Parse("I should look it up.\n</think>Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n", true, tools, true)
	if a.Reasoning != "I should look it up." || a.Thinking {
		t.Errorf("reasoning %q (thinking %v)", a.Reasoning, a.Thinking)
	}
	if len(a.ToolCalls) != 1 || a.ToolCalls[0].Function.Name != "get_weather" || a.ToolCalls[0].Function.Arguments != `{"city":"Paris","days":3}` {
		t.Errorf("tool calls %+v", a.ToolCalls)
	}
}
