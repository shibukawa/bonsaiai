package mcp

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/ai/agent/coding"
	"github.com/shibukawa/bonsaiai/ai/text"
)

// CodingTools are the server's tools as tools of the coding agent (coding.Config.Extra), named
// SERVER_TOOL so that two servers' tools do not meet: one the server does not mark read only
// writes (the agent asks before it runs), and one the server says failed fails.
func (c *Client) CodingTools(ctx context.Context) ([]*coding.Tool, error) {
	ts, err := c.Tools(ctx)
	if err != nil {
		return nil, err
	}
	var out []*coding.Tool
	for _, t := range ts {
		name := ToolName(c.Name, t.Name)
		params := t.InputSchema
		if len(params) == 0 || string(params) == "null" {
			params = json.RawMessage(`{"type": "object", "properties": {}}`)
		}
		about := strings.TrimSpace(t.Description)
		if c.Name != "" {
			about = strings.TrimSpace(fmt.Sprintf("(%s) %s", c.Name, about))
		}
		decl, err := json.Marshal(map[string]any{"type": "function", "function": map[string]any{"name": name, "description": about, "parameters": params}})
		if err != nil {
			return nil, err
		}
		d, err := text.ParseTool(decl)
		if err != nil {
			return nil, fmt.Errorf("mcp: %s: %w", t.Name, err)
		}
		tool := t.Name
		out = append(out, &coding.Tool{
			Name: name, Decl: d, Writes: !t.ReadOnly,
			Describe: func(args map[string]any) string { return describe(args) },
			Run: func(ctx context.Context, args map[string]any) coding.Outcome {
				r, err := c.CallMedia(ctx, tool, args)
				if err != nil {
					return coding.Outcome{Text: "The tool failed: " + err.Error(), Failed: true}
				}
				if strings.TrimSpace(r.Text) == "" {
					r.Text = "(no output)"
				}
				return coding.Outcome{Text: r.Text, Failed: r.Failed, Media: r.Media}
			},
		})
	}
	return out, nil
}

// ToolName is the name of a server's tool for the model: SERVER_TOOL, of letters, digits, _
// and -, at most 64 characters (what the APIs of tools allow).
func ToolName(server, tool string) string {
	clean := func(s string) string {
		return strings.Map(func(r rune) rune {
			switch {
			case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '_', r == '-':
				return r
			}
			return '_'
		}, s)
	}
	name := clean(tool)
	if server != "" {
		name = clean(server) + "_" + name
	}
	if len(name) > 64 {
		name = name[:64]
	}
	return name
}

// describe is what a call does in a few words: its arguments, on one line.
func describe(args map[string]any) string {
	if len(args) == 0 {
		return ""
	}
	b, _ := json.Marshal(args)
	s := string(b)
	if r := []rune(s); len(r) > 120 {
		s = string(r[:119]) + "…"
	}
	return s
}
