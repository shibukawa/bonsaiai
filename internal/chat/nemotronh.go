package chat

import (
	"fmt"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/pyjson"
)

// NemotronH is the chat format of nvidia/Nemotron-Labs-Cascade-3-30B-A3B (its chat_template.jinja):
// ChatML turns, always a system turn, the thinking in <think> right after the answer's start (an
// empty <think></think> without it), the tools declared in the system turn as XML (each parameter
// a <parameter> of its own) and called in the XML form Qwen3.5's also uses (<tool_call><function=NAME>
// <parameter=KEY>), the tools' responses in a turn of the tool role. The template keeps the
// thinking of every earlier answer (its truncate_history_thinking is off by default).
var NemotronH Template = nemotronHFormat{}

type nemotronHFormat struct{}

func (nemotronHFormat) Stops() []string { return []string{"<|im_end|>", "</s>"} }

func (nemotronHFormat) Think() (open, close, end string) {
	return "<think>", "</think>", thinkOver + "</think>"
}

// Render writes what the template does with add_generation_prompt, and enable_thinking unless
// o.NoThink.
func (nemotronHFormat) Render(msgs []Message, tools []Tool, o Options) (string, bool, error) {
	if len(msgs) == 0 {
		return "", false, fmt.Errorf("chat: no messages")
	}
	var sb strings.Builder
	first, system := 0, ""
	if msgs[0].Role == "system" {
		system, first = msgs[0].Content.Text, 1
	}
	sb.WriteString("<|im_start|>system\n" + system)
	if len(tools) > 0 {
		if system != "" {
			sb.WriteString("\n\n")
		}
		sb.WriteString("# Tools\n\nYou have access to the following functions:\n\n<tools>")
		for _, t := range tools {
			nemotronHTool(&sb, t.raw)
		}
		sb.WriteString(qwen35Tools)
	}
	sb.WriteString("<|im_end|>\n")
	for i := first; i < len(msgs); i++ {
		m := msgs[i]
		switch m.Role {
		case "assistant":
			content := m.Content.Text
			if m.Reasoning != nil && strings.TrimSpace(*m.Reasoning) != "" {
				content = "<think>" + strings.TrimSpace(*m.Reasoning) + "</think>" + strings.TrimSpace(content)
			} else if !strings.Contains(content, "<think>") && !strings.Contains(content, "</think>") {
				content = "<think></think>" + content
			}
			if len(m.ToolCalls) == 0 {
				sb.WriteString("<|im_start|>assistant\n" + strings.TrimSpace(content) + "<|im_end|>\n")
				continue
			}
			sb.WriteString("<|im_start|>assistant\n")
			if c := strings.TrimSpace(content); c != "" {
				sb.WriteString(c + "\n")
			} else {
				sb.WriteString("<think></think>")
			}
			for _, tc := range m.ToolCalls {
				if err := qwen35Call(&sb, tc, false); err != nil {
					return "", false, err
				}
				sb.WriteString("\n")
			}
			sb.WriteString("<|im_end|>\n")
		case "tool":
			if i > first && msgs[i-1].Role != "tool" {
				sb.WriteString("<|im_start|>tool\n")
			}
			sb.WriteString("<tool_response>\n" + m.Content.Text + "\n</tool_response>\n")
			if i == len(msgs)-1 || msgs[i+1].Role != "tool" {
				sb.WriteString("<|im_end|>\n")
			}
		default:
			// user, system and any other role: the content as it is
			sb.WriteString("<|im_start|>" + m.Role + "\n" + m.Content.Text + "<|im_end|>\n")
		}
	}
	sb.WriteString("<|im_start|>assistant\n")
	if o.NoThink {
		sb.WriteString("<think></think>")
		return sb.String(), false, nil
	}
	sb.WriteString("<think>")
	return sb.String(), true, nil
}

// nemotronHTool writes a tool's declaration as the template does: its name, description and
// parameters as XML elements, each other key of a parameter, of the parameters and of the tool
// an element of its name (an object or a list as JSON, anything else as Python's str() of it).
func nemotronHTool(sb *strings.Builder, f *pyjson.Value) {
	sb.WriteString("\n<function>\n<name>" + pyStr(f.Get("name")) + "</name>")
	if d := f.Get("description"); d != nil {
		sb.WriteString("\n<description>" + strings.TrimSpace(pyStr(d)) + "</description>")
	}
	sb.WriteString("\n<parameters>")
	ps := f.Get("parameters")
	if props := ps.Get("properties"); ps != nil && ps.Kind == '{' && props != nil && props.Kind == '{' {
		for i, name := range props.Keys {
			p := props.Fields[i]
			sb.WriteString("\n<parameter>\n<name>" + name + "</name>")
			if t := p.Get("type"); t != nil {
				sb.WriteString("\n<type>" + pyStr(t) + "</type>")
			}
			if d := p.Get("description"); d != nil {
				sb.WriteString("\n<description>" + strings.TrimSpace(pyStr(d)) + "</description>")
			}
			if e := p.Get("enum"); e != nil {
				sb.WriteString("\n<enum>")
				e.Write(sb)
				sb.WriteString("</enum>")
			}
			nemotronHExtra(sb, p, "name", "type", "description", "enum")
			sb.WriteString("\n</parameter>")
		}
	}
	nemotronHExtra(sb, ps, "type", "properties", "required")
	if r := ps.Get("required"); ps != nil && ps.Kind == '{' && r != nil {
		sb.WriteString("\n<required>")
		r.Write(sb)
		sb.WriteString("</required>")
	}
	sb.WriteString("\n</parameters>")
	nemotronHExtra(sb, f, "type", "name", "description", "parameters")
	sb.WriteString("\n</function>")
}

// nemotronHExtra writes the keys of v, an object, but handled (the template's render_extra_keys).
func nemotronHExtra(sb *strings.Builder, v *pyjson.Value, handled ...string) {
	if v == nil || v.Kind != '{' {
		return
	}
	for i, k := range v.Keys {
		if slices.Contains(handled, k) {
			continue
		}
		sb.WriteString("\n<" + k + ">")
		if x := v.Fields[i]; x.Kind == '{' || x.Kind == '[' {
			x.Write(sb)
		} else {
			sb.WriteString(pyStr(x))
		}
		sb.WriteString("</" + k + ">")
	}
}

// Parse takes apart an answer as Qwen3.5's: the thinking up to </think>, then the content and the
// tool calls; a finished answer whose thinking never closed but holds a whole tool call is taken
// as closed before the call.
func (nemotronHFormat) Parse(text string, thinking bool, tools []Tool, final bool) Answer {
	a := Parse(closeAtCall(text, thinking, final), thinking, tools, final)
	a.Reasoning = strings.TrimLeft(a.Reasoning, "\n")
	if !a.Thinking {
		a.Reasoning = strings.TrimRight(a.Reasoning, "\n")
	}
	return a
}
