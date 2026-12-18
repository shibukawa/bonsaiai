package coding

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// What a model is told when a call goes wrong, and the calls it writes as text: the replies say
// how to call again, so that it does not conclude the tools are gone. Seen in the tsumimahjong
// runs (2026-12-18): gpt-oss-20b called bash with no command, read "command is required." as "we
// cannot run tools" and repeated itself until the task was cut; LFM3-1.7B wrote
// <function=list_dir><parameter=path>/root</parameter></function> in its answer (another model
// family's format, a tool that does not exist), which ended the task as its answer.

// examples are a call of each tool, for the replies to a call without its arguments.
var examples = map[string]string{
	"bash":   `{"command": "ls"}`,
	"check":  `{"command": "go test ./..."}`,
	"read":   `{"path": "main.go"}`,
	"edit":   `{"path": "main.go", "old": "text copied from the file", "new": "its replacement"}`,
	"write":  `{"path": "main.go", "content": "the whole file"}`,
	"search": `{"query": "words to look up"}`,
	"fetch":  `{"url": "https://example.com/page"}`,
}

// normalizeArgs takes the arguments a model's training gave a tool under other names into the
// tool's own: bash's and check's command as "cmd" or an array (gpt-oss-20b, 2026-12-18, called
// bash with {"cmd": ["bash", "-lc", "ls -R"]}, its training's exec tool, three times in a row,
// and the task was cut for repeating itself).
func normalizeArgs(tool string, args map[string]any) {
	if tool == "read" {
		// line_start and line_end (gpt-oss-20b's, 2026-12-18) as offset and limit
		start, okS := args["line_start"].(float64)
		end, okE := args["line_end"].(float64)
		if _, has := args["offset"]; okS && !has {
			args["offset"] = start
		}
		if _, has := args["limit"]; okE && !has {
			args["limit"] = end - max(start, 1) + 1
		}
		delete(args, "line_start")
		delete(args, "line_end")
		return
	}
	if tool != "bash" && tool != "check" {
		return
	}
	v, ok := args["command"]
	if !ok || v == nil {
		if v, ok = args["cmd"]; !ok {
			return
		}
		delete(args, "cmd")
	}
	switch c := v.(type) {
	case string:
		args["command"] = c
	case []any:
		var parts []string
		for _, p := range c {
			if s, ok := p.(string); ok {
				parts = append(parts, s)
			}
		}
		// ["bash", "-lc", "ls -R"]: the script; else the words, quoted where they need it
		if len(parts) == 3 && (parts[0] == "bash" || parts[0] == "sh") && strings.HasPrefix(parts[1], "-") && strings.Contains(parts[1], "c") {
			args["command"] = parts[2]
			return
		}
		for i, p := range parts {
			if p == "" || strings.ContainsAny(p, " \t\n'\"$`\\|&;<>()*?[]{}~#") {
				parts[i] = "'" + strings.ReplaceAll(p, "'", `'\''`) + "'"
			}
		}
		args["command"] = strings.Join(parts, " ")
	}
}

// mayBeEmpty are the arguments whose empty string is a value (an edit that deletes, an empty file).
var mayBeEmpty = map[string]bool{"new": true, "content": true}

// missingArgs is the reply to a call of t without its required arguments ("" when it has them):
// what each is and a call that has them, and that the tool works.
func missingArgs(t *Tool, args map[string]any) string {
	var schema struct {
		Properties map[string]struct {
			Description string `json:"description"`
		} `json:"properties"`
		Required []string `json:"required"`
	}
	if json.Unmarshal(t.Decl.Parameters, &schema) != nil {
		return ""
	}
	var missing []string
	for _, k := range schema.Required {
		v, ok := args[k]
		if s, isStr := v.(string); !ok || v == nil || isStr && strings.TrimSpace(s) == "" && !mayBeEmpty[k] {
			d := schema.Properties[k].Description
			if d != "" {
				missing = append(missing, fmt.Sprintf("%q (%s)", k, strings.ToLower(d[:1])+d[1:]))
			} else {
				missing = append(missing, fmt.Sprintf("%q", k))
			}
		}
	}
	if len(missing) == 0 {
		return ""
	}
	ex := examples[t.Name]
	if ex == "" {
		parts := make([]string, len(schema.Required))
		for i, k := range schema.Required {
			parts[i] = fmt.Sprintf("%q: \"...\"", k)
		}
		ex = "{" + strings.Join(parts, ", ") + "}"
	}
	return fmt.Sprintf("The %s call has no %s. The tool works: call %s again with its arguments, as %s.",
		t.Name, strings.Join(missing, " and "), t.Name, ex)
}

var (
	// <function=NAME> <parameter=KEY>VALUE</parameter> ... </function> (Qwen3-Coder's format)
	xmlCallRe  = regexp.MustCompile(`(?s)<function=([\w.-]+)>(.*?)(?:</function>|$)`)
	xmlParamRe = regexp.MustCompile(`(?s)<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>`)
	// <tool_call>{"name": ..., "arguments": {...}}</tool_call> (Hermes' format)
	jsonCallRe = regexp.MustCompile(`(?s)<tool_call>\s*(\{.*?\})\s*</tool_call>`)
	// the markup around them, left out of the answer's text
	callMarkupRe = regexp.MustCompile(`(?s)</?tool_call>|<function=[\w.-]+>.*?(?:</function>|$)`)
)

// textCalls reads tool calls a model wrote in its answer's text in another format than its own
// (none in its native form came back): Qwen3-Coder's XML and Hermes' JSON in <tool_call>. It
// returns them and the text without them; none when the text has no such call.
func textCalls(answer string) ([]text.ToolCall, string) {
	var calls []text.ToolCall
	for _, m := range xmlCallRe.FindAllStringSubmatch(answer, -1) {
		args := map[string]any{}
		for _, p := range xmlParamRe.FindAllStringSubmatch(m[2], -1) {
			args[p[1]] = p[2]
		}
		b, _ := json.Marshal(args)
		calls = append(calls, text.ToolCall{Name: m[1], Arguments: string(b)})
	}
	if len(calls) == 0 {
		for _, m := range jsonCallRe.FindAllStringSubmatch(answer, -1) {
			var c struct {
				Name      string          `json:"name"`
				Arguments json.RawMessage `json:"arguments"`
			}
			if json.Unmarshal([]byte(m[1]), &c) != nil || c.Name == "" {
				continue
			}
			args := strings.TrimSpace(string(c.Arguments))
			if args == "" || args == "null" {
				args = "{}"
			}
			calls = append(calls, text.ToolCall{Name: c.Name, Arguments: args})
		}
		if len(calls) == 0 {
			return nil, answer
		}
		return calls, strings.TrimSpace(jsonCallRe.ReplaceAllString(answer, ""))
	}
	return calls, strings.TrimSpace(callMarkupRe.ReplaceAllString(answer, ""))
}

// listDirMax is the most entries listDir names.
const listDirMax = 200

// listDir is a read of the directory abs (path as the model wrote it): its entries, a directory's
// name ending in /, as ls would show them.
func listDir(path, abs string) Outcome {
	ents, err := os.ReadDir(abs)
	if err != nil {
		return failed(err.Error())
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "%s is a directory of %d entries:\n", path, len(ents))
	for i, e := range ents {
		if i == listDirMax {
			fmt.Fprintf(&sb, "... and %d more (list them with bash)\n", len(ents)-i)
			break
		}
		name := e.Name()
		if e.IsDir() {
			name += "/"
		}
		sb.WriteString(name + "\n")
	}
	return Outcome{Text: strings.TrimRight(sb.String(), "\n")}
}

// projectRoots are where models' training kept the project (/testbed: FrogNano-4B's, /root:
// LFM3-1.7B's): a new file's path under one of them is taken in the working directory.
var projectRoots = []string{"root", "testbed", "workspace", "app", "project", "repo", "code", "src", "home/user"}

// foreignRoot takes an absolute path outside the working directory that names a file of it
// under another root (LFM3-1.7B read /root/AGENTS.md again and again, 2026-12-18): the path with
// its leading directories dropped until it names a file here; for create, a path under one of
// projectRoots whose directory is here. "" for none.
func (c *Config) foreignRoot(path string, create bool) string {
	slash := filepath.ToSlash(path)
	if c.alias != "" {
		if tail, ok := strings.CutPrefix(slash, c.alias+"/"); ok && tail != "" {
			p := filepath.Join(c.Dir, filepath.FromSlash(tail))
			if _, err := os.Stat(p); err == nil || create {
				return p
			}
		}
	}
	rest := strings.TrimLeft(slash, "/")
	parts := strings.Split(rest, "/")
	for i := 1; i < len(parts); i++ {
		p := filepath.Join(c.Dir, filepath.Join(parts[i:]...))
		if _, err := os.Stat(p); err == nil {
			if c.alias == "" && !create {
				c.alias = "/" + strings.Join(parts[:i], "/")
			}
			return p
		}
	}
	if !create {
		return ""
	}
	for _, r := range projectRoots {
		if tail, ok := strings.CutPrefix(rest, r+"/"); ok && tail != "" {
			p := filepath.Join(c.Dir, filepath.FromSlash(tail))
			if st, err := os.Stat(filepath.Dir(p)); err == nil && st.IsDir() {
				return p
			}
		}
	}
	return ""
}

// unalias puts the working directory for the model's alias of it in a command (cd /root/mahjong
// && go test ./...: LFM3-1.7B's, 2026-12-18), as its paths in files' calls are.
func (c *Config) unalias(command string) string {
	if c.alias == "" || !strings.Contains(command, c.alias) {
		return command
	}
	re := regexp.MustCompile(regexp.QuoteMeta(c.alias) + `(/|\b|$)`)
	return re.ReplaceAllStringFunc(command, func(m string) string {
		return c.Dir + strings.TrimPrefix(m, c.alias)
	})
}
