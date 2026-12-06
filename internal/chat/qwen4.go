package chat

import (
	"fmt"
	"strings"
)

// Qwen4 is the chat format of Qwen/Qwen4-35B-A3B, as its encoder (encoding_qwen4.py's
// Qwen4ChatEncoder, which the model card puts before the compatibility template) writes it:
//
//   - a system turn of its own first, "Reasoning effort is set to E." (E xhigh, high, low or
//     off), which the tools' declarations follow when there are tools; the messages' system turns
//     after it, where they are
//   - every assistant turn of the history with its thinking in a tight <think>…</think> (empty
//     when there is none), its content right after it and its tool calls right after that (the
//     XML form of Qwen3.6, arguments other than strings as JSON): preserve_thinking, the
//     encoder's default, which this keeps always (a request's preserve_thinking is a bool here,
//     which cannot say "not given"); the prompt of an earlier turn stays the start of the next
//   - a tool's result a turn of the role tool of its own
//   - the answer opened with <think> (no newline), or with <think></think> for the effort off
//
// The effort is o.Effort's (reasoning_effort: none and minimal are off, medium is high), off
// with o.NoThink unless low was asked, high by default. Tool results are kept in the order sent
// (the encoder reorders them to the calls' order by tool_call_id).
var Qwen4 Template = qwen4Format{}

type qwen4Format struct{}

func (qwen4Format) Stops() []string { return []string{"<|im_end|>", "<|endoftext|>"} }

func (qwen4Format) Think() (open, close, end string) {
	return "<think>", "</think>", thinkOver + "</think>"
}

// qwen4Effort is the reasoning effort the prompt states.
func qwen4Effort(o Options) string {
	e := "high"
	switch o.Effort {
	case "xhigh":
		e = "xhigh"
	case "low":
		return "low" // (the server turns thinking off for low: a small model's side tasks)
	case "none", "minimal", "off":
		e = "off"
	}
	if o.NoThink {
		e = "off"
	}
	return e
}

// qwen4ToolsHead and qwen4ToolsTail surround the tools' declarations.
const (
	qwen4ToolsHead = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
	qwen4ToolsTail = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
)

func (qwen4Format) Render(msgs []Message, tools []Tool, o Options) (string, bool, error) {
	if len(msgs) == 0 {
		return "", false, fmt.Errorf("chat: no messages")
	}
	effort := qwen4Effort(o)
	var sb strings.Builder
	sb.WriteString("<|im_start|>system\nReasoning effort is set to " + effort + ".")
	if len(tools) > 0 {
		sb.WriteString("\n\n" + qwen4ToolsHead)
		for _, t := range tools {
			sb.WriteString("{\"type\": \"function\", \"function\": " + toolJSON(t.raw) + "}\n")
		}
		sb.WriteString(qwen4ToolsTail)
	}
	sb.WriteString("<|im_end|>\n")
	for _, m := range msgs {
		content := m.Content.Text
		switch m.Role {
		case "system", "developer":
			sb.WriteString("<|im_start|>system\n" + content + "<|im_end|>\n")
		case "user":
			sb.WriteString("<|im_start|>user\n" + content + "<|im_end|>\n")
		case "assistant":
			reasoning := ""
			if m.Reasoning != nil {
				reasoning = *m.Reasoning
			} else if j := strings.LastIndex(content, "</think>"); j >= 0 {
				r := content[:j]
				if k := strings.LastIndex(r, "<think>"); k >= 0 {
					r = r[k+len("<think>"):]
				}
				reasoning, content = r, content[j+len("</think>"):]
			}
			sb.WriteString("<|im_start|>assistant\n<think>" + strings.TrimSpace(reasoning) + "</think>" + strings.TrimSpace(content))
			for _, tc := range m.ToolCalls {
				if err := qwen35Call(&sb, tc, true); err != nil {
					return "", false, err
				}
			}
			sb.WriteString("<|im_end|>\n")
		case "tool":
			sb.WriteString("<|im_start|>tool\n" + content + "\n<|im_end|>\n")
		default:
			return "", false, fmt.Errorf("chat: unexpected message role %q", m.Role)
		}
	}
	sb.WriteString("<|im_start|>assistant\n<think>")
	if effort == "off" {
		sb.WriteString("</think>")
		return sb.String(), false, nil
	}
	return sb.String(), true, nil
}

// Parse takes apart an answer: the thinking up to </think> (which may come first, the model
// choosing not to think), then the content and the tool calls.
func (qwen4Format) Parse(text string, thinking bool, tools []Tool, final bool) Answer {
	a := Parse(text, thinking, tools, final)
	a.Reasoning = strings.TrimLeft(a.Reasoning, "\n")
	if !a.Thinking {
		a.Reasoning = strings.TrimRight(a.Reasoning, "\n")
	}
	a.Content = strings.TrimLeft(a.Content, "\n")
	return a
}
