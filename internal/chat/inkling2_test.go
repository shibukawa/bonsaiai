package chat

import (
	"encoding/json"
	"os"
	"testing"
)

// Inkling2.Render gives what Inkling-2-Mini's chat_template.jinja renders
// (tools/ref/template_golden.py --inkling --text-content): the effort before the first message
// not a system one, the tools' declaration, thinking, tool calls with their arguments' keys sorted
// and Python's numbers, a tool's name by its call, the end of each assistant turn.
func TestInkling2RenderMatchesTemplate(t *testing.T) {
	raw, err := os.ReadFile("testdata/inkling2_template.json")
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
			got, thinking, err := Inkling2.Render(c.Messages, c.Tools, Options{NoThink: c.NoThink})
			if err != nil {
				t.Fatal(err)
			}
			if thinking {
				t.Error("the prompt ends before the model opens its message, not inside thinking")
			}
			if got != c.Want {
				t.Errorf("got\n%q\nwant\n%q", got, c.Want)
			}
		})
	}
	if tp, err := TemplateFor("inkling2loop"); err != nil || tp != Inkling2 {
		t.Errorf("TemplateFor(inkling2loop) = %v, %v", tp, err)
	}
}

// Inkling2.Parse reads the model's messages: thinking as reasoning, text as content, an
// invoke_tool_json message as a tool call; a cut text is still inside its message. The answer is
// the one Inkling-2-Mini gave on the Neural Engine.
func TestInkling2Parse(t *testing.T) {
	answer := "<|message_model|><|content_thinking|>Need answer concise in Japanese.<|end_message|><|message_model|><|content_text|>東京です。<|end_message|><|content_model_end_sampling|>"
	a := Inkling2.Parse(answer, false, nil, true)
	if a.Reasoning != "Need answer concise in Japanese." || a.Content != "東京です。" || a.Thinking || len(a.ToolCalls) > 0 {
		t.Errorf("parsed %+v", a)
	}
	a = Inkling2.Parse("<|message_model|><|content_thinking|>Still thinking", false, nil, false)
	if !a.Thinking || a.Reasoning != "Still thinking" || a.Content != "" {
		t.Errorf("cut inside thinking: %+v", a)
	}
	call := `<|message_model|><|content_text|>Let me look.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Kyoto","days":2}}<|end_message|><|content_model_end_sampling|>`
	a = Inkling2.Parse(call, false, nil, true)
	if !a.Calling || len(a.ToolCalls) != 1 || a.ToolCalls[0].Function.Name != "get_weather" || a.ToolCalls[0].Function.Arguments != `{"city":"Kyoto","days":2}` || a.Content != "Let me look." {
		t.Errorf("tool call: %+v", a)
	}
	a = Inkling2.Parse(`<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_wea`, false, nil, false)
	if !a.Calling || len(a.ToolCalls) != 0 {
		t.Errorf("a call not ended yet: %+v", a)
	}
}
