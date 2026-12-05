package chat

import (
	"fmt"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/pyjson"
)

// Inkling2 is the chat format of thinkingmachines/Inkling-2-Mini (its chat_template.jinja): every
// message is <|message_ROLE|>[NAME]<|content_KIND|>TEXT<|end_message|>, the kinds text, thinking,
// xml (the tools' declaration) and invoke_tool_json (a tool call); an assistant turn's messages
// end with <|content_model_end_sampling|>. Before the first message that is not a system one a
// system message gives the thinking effort: 0 with o.NoThink, else 0.9, the template's default.
// The template writes no generation prompt: the model opens its message itself, thinking first
// (<|message_model|><|content_thinking|>) unless the effort is 0.
var Inkling2 Template = inkling2Format{}

type inkling2Format struct{}

const (
	inklingEnd   = "<|end_message|>"
	inklingTurn  = "<|content_model_end_sampling|>"
	inklingModel = "<|message_model|>"
)

func (inkling2Format) Stops() []string { return []string{inklingTurn, "<|endoftext|>"} }

// Think is the thinking message's kind and its end; the end fed to stop it ends the message, and
// the model opens its answer's.
func (inkling2Format) Think() (open, close, end string) {
	return "<|content_thinking|>", inklingEnd, thinkOver + inklingEnd
}

var inklingRoles = map[string]string{"user": "<|message_user|>", "assistant": inklingModel, "system": "<|message_system|>", "tool": "<|message_tool|>"}

func (inkling2Format) Render(msgs []Message, tools []Tool, o Options) (string, bool, error) {
	if len(msgs) == 0 {
		return "", false, fmt.Errorf("chat: no messages")
	}
	var sb strings.Builder
	if len(tools) > 0 {
		sb.WriteString("<|message_system|>tool_declare<|content_xml|>[")
		for i, t := range tools {
			if i > 0 {
				sb.WriteByte(',')
			}
			f := t.raw
			spec := &pyjson.Value{Kind: '{'}
			add := func(k string, v *pyjson.Value) {
				spec.Keys, spec.Fields = append(spec.Keys, k), append(spec.Fields, v)
			}
			str := func(s string) *pyjson.Value { return &pyjson.Value{Kind: '"', Str: s} }
			desc := ""
			if d := f.Get("description"); d.Truthy() {
				desc = d.Str
			}
			add("description", str(desc))
			add("name", f.Get("name"))
			params := f.Get("parameters")
			if !params.Truthy() {
				params = &pyjson.Value{Kind: '{'}
			}
			add("parameters", params)
			add("type", str("function"))
			writeCompact(&sb, spec, true)
		}
		sb.WriteString("]" + inklingEnd)
	}
	effort := false
	for i, m := range msgs {
		role, ok := inklingRoles[m.Role]
		if !ok {
			return "", false, fmt.Errorf("chat: unexpected message role %q", m.Role)
		}
		if len(m.Content.Media) > 0 {
			return "", false, fmt.Errorf("chat: Inkling 2 takes text alone here")
		}
		if !effort && m.Role != "system" {
			inklingEffort(&sb, o)
			effort = true
		}
		header := role
		switch {
		case m.Role == "tool" && m.Name != "":
			header += m.Name
		case m.Role == "tool" && m.ToolCallID != "":
			// the name of the call it answers, the last one of that id
			for _, prev := range msgs[:i] {
				if prev.Role != "assistant" {
					continue
				}
				for _, tc := range prev.ToolCalls {
					if tc.ID == m.ToolCallID && tc.Function.Name != "" {
						header = role + tc.Function.Name
					}
				}
			}
		case m.Role == "assistant" && m.Name != "":
			header += m.Name
		}
		if m.Role == "assistant" && m.Reasoning != nil && *m.Reasoning != "" {
			sb.WriteString(header + "<|content_thinking|>" + *m.Reasoning + inklingEnd)
		}
		text := m.Content.Text
		if text != "" || !(m.Role == "assistant" && (len(m.ToolCalls) > 0 || m.Reasoning != nil && *m.Reasoning != "")) {
			sb.WriteString(header + "<|content_text|>" + text + inklingEnd)
		}
		if m.Role == "assistant" {
			for _, tc := range m.ToolCalls {
				name := tc.Function.Name
				if m.Name != "" && m.Name != name {
					return "", false, fmt.Errorf("chat: the assistant's name %s is not its tool call's %s", m.Name, name)
				}
				args := &pyjson.Value{Kind: '{'}
				if a := strings.TrimSpace(tc.Function.Arguments); a != "" {
					v, err := pyjson.Parse([]byte(a))
					if err != nil {
						return "", false, fmt.Errorf("chat: tool call %s: %w", name, err)
					}
					if v.Kind != '{' && !v.IsNull() {
						return "", false, fmt.Errorf("chat: tool call %s's arguments are not an object", name)
					}
					if v.Kind == '{' {
						args = v
					}
				}
				sb.WriteString(inklingModel + name + "<|content_invoke_tool_json|>{\"name\":")
				pyjson.String(&sb, name)
				sb.WriteString(",\"args\":{")
				// the keys sorted (dictsort), each value as tojson with separators (",", ":")
				order := make([]int, len(args.Keys))
				for k := range order {
					order[k] = k
				}
				slices.SortStableFunc(order, func(a, b int) int { return strings.Compare(args.Keys[a], args.Keys[b]) })
				for k, j := range order {
					if k > 0 {
						sb.WriteByte(',')
					}
					pyjson.String(&sb, args.Keys[j])
					sb.WriteByte(':')
					writeCompact(&sb, args.Fields[j], false)
				}
				sb.WriteString("}}" + inklingEnd)
			}
			sb.WriteString(inklingTurn)
		}
	}
	if !effort {
		inklingEffort(&sb, o)
	}
	return sb.String(), false, nil
}

func inklingEffort(sb *strings.Builder, o Options) {
	effort := "0.9"
	if o.NoThink {
		effort = "0"
	}
	sb.WriteString("<|message_system|><|content_text|>Thinking effort level: " + effort + inklingEnd)
}

// writeCompact writes v as json.dumps(v, separators=(",", ":"), ensure_ascii=False) does, the
// keys sorted with sortKeys, a number as Python writes the float or int it reads.
func writeCompact(sb *strings.Builder, v *pyjson.Value, sortKeys bool) {
	switch v.Kind {
	case '{':
		order := make([]int, len(v.Keys))
		for i := range order {
			order[i] = i
		}
		if sortKeys {
			slices.SortStableFunc(order, func(a, b int) int { return strings.Compare(v.Keys[a], v.Keys[b]) })
		}
		sb.WriteByte('{')
		for k, i := range order {
			if k > 0 {
				sb.WriteByte(',')
			}
			pyjson.String(sb, v.Keys[i])
			sb.WriteByte(':')
			writeCompact(sb, v.Fields[i], sortKeys)
		}
		sb.WriteByte('}')
	case '[':
		sb.WriteByte('[')
		for i, f := range v.Fields {
			if i > 0 {
				sb.WriteByte(',')
			}
			writeCompact(sb, f, sortKeys)
		}
		sb.WriteByte(']')
	case 'n':
		sb.WriteString(pyNumber(v.Str))
	default:
		v.Write(sb)
	}
}

// Parse takes apart an answer in Inkling 2's messages: a thinking message's text is the reasoning,
// a text message's the content, an invoke_tool_json message a tool call (its JSON's args the
// arguments). A message not ended yet is still being written.
func (inkling2Format) Parse(text string, thinking bool, tools []Tool, final bool) Answer {
	var a Answer
	var reasoning, content []string
	text = strings.TrimSuffix(text, inklingTurn)
	for _, msg := range strings.Split(text, inklingModel) {
		kind, body := "", ""
		for _, k := range []string{"<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"} {
			if i := strings.Index(msg, k); i >= 0 {
				kind, body = k, msg[i+len(k):]
				break
			}
		}
		if kind == "" {
			continue // a header so far (a tool's name)
		}
		i := strings.Index(body, inklingEnd)
		ended := i >= 0
		if ended {
			body = body[:i]
		}
		switch kind {
		case "<|content_thinking|>":
			if !ended {
				body = validPrefix(body)
				a.Thinking = !final
			}
			reasoning = append(reasoning, body)
		case "<|content_text|>":
			if !ended {
				body = validPrefix(body)
			}
			content = append(content, body)
		default:
			a.Calling = true
			if !ended && !final {
				continue
			}
			call, err := pyjson.Parse([]byte(body))
			if err != nil || call.Kind != '{' {
				continue
			}
			var tc ToolCall
			tc.ID = fmt.Sprintf("call_%d", len(a.ToolCalls))
			tc.Type = "function"
			if n := call.Get("name"); n != nil {
				tc.Function.Name = n.Str
			}
			if args := call.Get("args"); args != nil {
				var sb strings.Builder
				writeCompact(&sb, args, false)
				tc.Function.Arguments = sb.String()
			} else {
				tc.Function.Arguments = "{}"
			}
			a.ToolCalls = append(a.ToolCalls, tc)
		}
	}
	a.Reasoning = strings.Join(reasoning, "\n")
	a.Content = strings.Join(content, "\n")
	return a
}
