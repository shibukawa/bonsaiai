package chat

import (
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/pyjson"
)

// NemotronH is the chat format of NVIDIA's Nemotron-H chat models (chat_template.jinja of
// Nemotron-Labs-Cascade-3-30B-A3B, Nemotron-3-Nano's): ChatML turns, always a system turn (empty
// when there is no system message), the tools declared in it in an XML of their own (<function>
// <name> <description> <parameters> <parameter>), tool calls in the XML form of Qwen3.5's
// (<tool_call><function=NAME><parameter=KEY>), thinking in <think> right after the assistant's
// turn opens, and the results of tools in a turn of the role tool. Every assistant message keeps
// its thinking, as the template does by default (truncate_history_thinking false, as NVIDIA's
// serving command sets it); one without gets an empty <think></think>.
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
			sb.WriteString("<|im_start|>assistant\n")
			if len(m.ToolCalls) == 0 {
				sb.WriteString(strings.TrimSpace(content) + "<|im_end|>\n")
				continue
			}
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
		case "user", "system":
			sb.WriteString("<|im_start|>" + m.Role + "\n" + m.Content.Text + "<|im_end|>\n")
		case "tool":
			if i > first && msgs[i-1].Role != "tool" {
				sb.WriteString("<|im_start|>tool\n")
			}
			sb.WriteString("<tool_response>\n" + m.Content.Text + "\n</tool_response>\n")
			if i == len(msgs)-1 || msgs[i+1].Role != "tool" {
				sb.WriteString("<|im_end|>\n")
			}
		default:
			return "", false, fmt.Errorf("chat: unexpected message role %q", m.Role)
		}
	}
	if o.NoThink {
		sb.WriteString("<|im_start|>assistant\n<think></think>")
		return sb.String(), false, nil
	}
	sb.WriteString("<|im_start|>assistant\n<think>")
	return sb.String(), true, nil
}

// nemotronHTool writes a tool's declaration as the template does: its name, description and
// parameters (each with its name, type, description, enum and its other keys), the parameters'
// other keys and required, and the tool's other keys (render_extra_keys: an object or a list as
// JSON, anything else as Python's str() of it).
func nemotronHTool(sb *strings.Builder, f *pyjson.Value) {
	sb.WriteString("\n<function>\n<name>" + f.Get("name").Str + "</name>")
	if d := f.Get("description"); d != nil {
		sb.WriteString("\n<description>" + strings.TrimSpace(pyStr(d)) + "</description>")
	}
	sb.WriteString("\n<parameters>")
	params := f.Get("parameters")
	if props := params.Get("properties"); params != nil && params.Kind == '{' && props != nil && props.Kind == '{' {
		for i, name := range props.Keys {
			p := props.Fields[i]
			sb.WriteString("\n<parameter>\n<name>" + name + "</name>")
			if ty := p.Get("type"); ty != nil {
				sb.WriteString("\n<type>" + pyStr(ty) + "</type>")
			}
			if d := p.Get("description"); d != nil {
				sb.WriteString("\n<description>" + strings.TrimSpace(pyStr(d)) + "</description>")
			}
			if e := p.Get("enum"); e != nil {
				sb.WriteString("\n<enum>")
				e.Write(sb)
				sb.WriteString("</enum>")
			}
			extraKeys(sb, p, "name", "type", "description", "enum")
			sb.WriteString("\n</parameter>")
		}
	}
	extraKeys(sb, params, "type", "properties", "required")
	if r := params.Get("required"); r != nil {
		sb.WriteString("\n<required>")
		r.Write(sb)
		sb.WriteString("</required>")
	}
	sb.WriteString("\n</parameters>")
	extraKeys(sb, f, "type", "name", "description", "parameters", "defer_loading")
	sb.WriteString("\n</function>")
}

// extraKeys is the template's render_extra_keys: each key of the object v but those handled, as
// <KEY>VALUE</KEY>, an object or a list as JSON, anything else as Python's str() of it.
func extraKeys(sb *strings.Builder, v *pyjson.Value, handled ...string) {
	if v == nil || v.Kind != '{' {
		return
	}
	for i, k := range v.Keys {
		skip := false
		for _, h := range handled {
			skip = skip || k == h
		}
		if skip {
			continue
		}
		sb.WriteString("\n<" + k + ">")
		if f := v.Fields[i]; f.Kind == '{' || f.Kind == '[' {
			f.Write(sb)
		} else {
			sb.WriteString(pyStr(f))
		}
		sb.WriteString("</" + k + ">")
	}
}

// Parse takes apart an answer as Qwen3.5's (the same tool calls, the thinking up to </think>).
func (nemotronHFormat) Parse(text string, thinking bool, tools []Tool, final bool) Answer {
	return Qwen35.Parse(text, thinking, tools, final)
}
