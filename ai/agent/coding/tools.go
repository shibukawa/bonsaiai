package coding

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"go/parser"
	"go/scanner"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/ai/agent/memory"
	"github.com/shibukawa/bonsaiai/ai/text"
)

// Names are the tools, in the order they are offered: read, edit, write, bash, search, fetch,
// check, explore. With Config.Memory, remember and forget follow them.
var Names = []string{"read", "edit", "write", "bash", "search", "fetch", "check", "explore"}

// DefaultTools are the tools offered when Config.Tools names none: the four coding tools.
// search (the web, or Wikipedia) and fetch (a page) are offered when named.
var DefaultTools = Names[:4]

// Tool is one of the agent's tools: its declaration for the model, the rule it adds to the
// system prompt, and what it does.
type Tool struct {
	Name string
	// Rule is the line the tool adds to the rules of the system prompt ("" for none).
	Rule string
	// Decl is the function declaration sent with the request.
	Decl text.Tool
	// Writes says that the tool changes files or runs commands: Config.Allow is asked first.
	Writes bool
	// Describe says what a call does in a few words (the command, the path), for the screen.
	Describe func(args map[string]any) string
	// Run does the call and returns what it did, also when it failed.
	Run func(ctx context.Context, args map[string]any) Outcome
}

// Outcome is what a call did.
type Outcome struct {
	// Text is what the model is told.
	Text string
	// Failed says that the call did not do what it was asked: its arguments were wrong, the file
	// was not there, the command exited with an error or was killed, or it was not run.
	Failed bool
	// Change is the file that a call of edit or write changed (nil for none).
	Change *Change
	// Media are the images and clips the call returned (read of an image, an MCP tool's): the
	// model is shown them after the round's results, when it reads them (Session.Run).
	Media []text.Media
}

// Change is a file's content before and after a call changed it.
type Change struct {
	// Path is the file's absolute path.
	Path string
	// Old is its content before ("" when Created), New after.
	Old, New string
	// Created says that the file was not there before.
	Created bool
}

// Files reads and writes the files of read, edit and write: the disk (Disk), or an editor's
// buffers (ai/server/acp: a file open in the editor is read as it is there, unsaved changes and
// all, and a change goes into its buffer). Whether a file is there, and the directories, are the
// disk's.
type Files interface {
	ReadFile(ctx context.Context, path string) ([]byte, error)
	WriteFile(ctx context.Context, path string, data []byte, perm os.FileMode) error
}

// Disk is Files on the disk.
type Disk struct{}

func (Disk) ReadFile(_ context.Context, path string) ([]byte, error) { return os.ReadFile(path) }

func (Disk) WriteFile(_ context.Context, path string, data []byte, perm os.FileMode) error {
	return os.WriteFile(path, data, perm)
}

// files are the config's Files, else the disk.
func (s *Session) files() Files {
	if s.cfg.Files != nil {
		return s.cfg.Files
	}
	return Disk{}
}

// done and failed are the outcomes of a call that did what it was asked and of one that did not.
func done(text string) Outcome   { return Outcome{Text: text} }
func failed(text string) Outcome { return Outcome{Text: text, Failed: true} }

// buildTools builds the tools named in the config, in the order of Names.
func (s *Session) buildTools() ([]*Tool, error) {
	names := s.cfg.Tools
	if len(names) == 0 {
		names = DefaultTools
	}
	var out []*Tool
	for _, want := range Names {
		for _, n := range names {
			if n == want {
				out = append(out, s.tool(want))
				break
			}
		}
	}
	for _, n := range names {
		found := false
		for _, t := range out {
			found = found || t.Name == n
		}
		if !found {
			return nil, fmt.Errorf("coding: no tool %q; the tools are %s", n, strings.Join(Names, ", "))
		}
	}
	if s.cfg.Memory != nil {
		out = append(out, s.tool("remember"), s.tool("forget"))
	}
	for _, t := range s.cfg.Extra {
		if slices.ContainsFunc(out, func(u *Tool) bool { return u.Name == t.Name }) {
			return nil, fmt.Errorf("coding: a tool %q is offered twice", t.Name)
		}
		if t.Describe == nil {
			t.Describe = func(map[string]any) string { return "" }
		}
		out = append(out, t)
	}
	return out, nil
}

func (s *Session) tool(name string) *Tool {
	c := &s.cfg
	switch name {
	case "read":
		// a model that reads images or audio is told that read shows them, which "a text file"
		// does not say (docs/design/multimodal.md). A text-only model's declaration is as it was
		about := fmt.Sprintf("Read a text file. Returns up to %d lines; use offset and limit for the rest.", c.ReadLines)
		rule := "Read a file before you edit it (edit and write want that)."
		if what, see := s.reads(); what != "" {
			about = fmt.Sprintf("Read a file: a text file (up to %d lines; use offset and limit for the rest), or %s, which you are then shown.", c.ReadLines, what)
			rule += " To " + see + ", read it by its exact name."
		}
		return &Tool{
			Name: "read",
			Rule: rule,
			Decl: decl(fmt.Sprintf(`{"name": "read", "description": "%s",
 "parameters": {"type": "object", "properties": {
  "path": {"type": "string", "description": "Path of the file, relative to the working directory"},
  "offset": {"type": "integer", "description": "First line to read, counted from 1"},
  "limit": {"type": "integer", "description": "Number of lines to read"}},
  "required": ["path"]}}`, about)),
			Describe: func(args map[string]any) string {
				s := str(args, "path")
				if o := intArg(args, "offset", 0); o > 1 {
					s += fmt.Sprintf(" from line %d", o)
				}
				return s
			},
			Run: func(ctx context.Context, args map[string]any) Outcome { return s.read(ctx, args) },
		}
	case "edit":
		return &Tool{
			Name:   "edit",
			Rule:   "Use edit to change an existing file: old is copied exactly from the file and occurs once.",
			Writes: true,
			Decl: decl(`{"name": "edit", "description": "Replace one passage of a file. old must match the file exactly and occur once (or give line to say which).",
 "parameters": {"type": "object", "properties": {
  "path": {"type": "string", "description": "Path of the file, relative to the working directory"},
  "old": {"type": "string", "description": "Text to replace, copied exactly from the file"},
  "new": {"type": "string", "description": "Text that replaces it"},
  "line": {"type": "integer", "description": "When old occurs more than once: the line where the one to change begins"}},
  "required": ["path", "old", "new"]}}`),
			Describe: func(args map[string]any) string { return str(args, "path") },
			Run:      func(ctx context.Context, args map[string]any) Outcome { return s.edit(ctx, args) },
		}
	case "write":
		return &Tool{
			Name:   "write",
			Rule:   "Use write only for a new file or a complete rewrite. Build new code in small steps: a short first file (under 120 lines) that compiles, then a piece at a time. Put code in the call, not in your thinking.",
			Writes: true,
			Decl: decl(`{"name": "write", "description": "Create a file, or replace its whole content. Parent directories are created.",
 "parameters": {"type": "object", "properties": {
  "path": {"type": "string", "description": "Path of the file, relative to the working directory"},
  "content": {"type": "string", "description": "The whole content of the file"}},
  "required": ["path", "content"]}}`),
			Describe: func(args map[string]any) string { return str(args, "path") },
			Run:      func(ctx context.Context, args map[string]any) Outcome { return s.write(ctx, args) },
		}
	case "bash":
		return &Tool{
			Name:   "bash",
			Rule:   "Use bash for ls, grep, build and test commands, and check your work with it. Commands run in the current directory; do not cd.",
			Writes: true,
			Decl: decl(fmt.Sprintf(`{"name": "bash", "description": "Run a shell command in the working directory and return its output (stdout and stderr, the last %d lines).",
 "parameters": {"type": "object", "properties": {
  "command": {"type": "string", "description": "The command"},
  "timeout": {"type": "integer", "description": "Seconds before the command is killed (default %d)"}},
  "required": ["command"]}}`, c.TailLines, int(c.Timeout.Seconds()))),
			Describe: func(args map[string]any) string { return str(args, "command") },
			Run:      func(ctx context.Context, args map[string]any) Outcome { return c.bash(ctx, args) },
		}
	case "search":
		return &Tool{
			Name: "search",
			Rule: "For a question about facts (names, dates, places, people, works, measurements), call search first, with a short query: the names and words of the things asked about, written as the question writes them (do not translate or romanize a name). Answer from what the results say and name the source; when they do not answer, say so rather than guess. Arithmetic needs no search.",
			Decl: decl(fmt.Sprintf(`{"name": "search", "description": "Search %s. Returns the top results, each with a title, a URL and a snippet of the page.",
 "parameters": {"type": "object", "properties": {
  "query": {"type": "string", "description": "The search query: the names and words of the things asked about"}},
  "required": ["query"]}}`, c.Search.About())),
			Describe: func(args map[string]any) string { return str(args, "query") },
			Run:      func(ctx context.Context, args map[string]any) Outcome { return c.search(ctx, args) },
		}
	case "fetch":
		return &Tool{
			Name: "fetch",
			Rule: "Use fetch to read a page of the results when its snippet does not answer.",
			Decl: decl(fmt.Sprintf(`{"name": "fetch", "description": "Read a web page as text (the first %d characters).",
 "parameters": {"type": "object", "properties": {
  "url": {"type": "string", "description": "The URL of the page, from a search result"}},
  "required": ["url"]}}`, c.FetchChars)),
			Describe: func(args map[string]any) string { return str(args, "url") },
			Run:      func(ctx context.Context, args map[string]any) Outcome { return c.fetch(ctx, args) },
		}
	case "check":
		return &Tool{
			Name:   "check",
			Rule:   "When you change code, register with check a command that tests it (go test ./..., a build); it runs again after every edit and write, and you see its result.",
			Writes: true,
			Decl: decl(`{"name": "check", "description": "Register the command that checks the task, such as a test or a build. It runs now, and again after every edit and write; you see its result. Exit status 0 means it passes.",
 "parameters": {"type": "object", "properties": {
  "command": {"type": "string", "description": "The command, run in the working directory"}},
  "required": ["command"]}}`),
			Describe: func(args map[string]any) string { return str(args, "command") },
			Run:      func(ctx context.Context, args map[string]any) Outcome { return s.setCheck(ctx, args) },
		}
	case "explore":
		return &Tool{
			Name: "explore",
			Rule: "To find code, call explore with its name (a function, a type, Type.Method) or a few words before you grep or read files: one call shows its source, what uses it, what it uses and its tests.",
			Decl: decl(`{"name": "explore", "description": "Find code by name: the source of a function, method or type with its file and lines, what uses it, what it uses and the tests that reach it. A name is Name, Type.Method, pkg.Name, a file's or a directory's path; give several separated by spaces. Words, a route or a message find the names and the lines of the code that have them.",
 "parameters": {"type": "object", "properties": {
  "query": {"type": "string", "description": "Names of the code, or words"},
  "path": {"type": "string", "description": "A directory or a file to look in (optional)"}},
  "required": ["query"]}}`),
			Describe: func(args map[string]any) string { return str(args, "query") },
			Run:      func(ctx context.Context, args map[string]any) Outcome { return s.explore(args) },
		}
	case "remember":
		return &Tool{
			Name:     "remember",
			Rule:     memory.RememberRule,
			Decl:     text.Tool{Name: "remember", Description: memory.RememberDescription, Parameters: json.RawMessage(memory.RememberParameters)},
			Describe: func(args map[string]any) string { return str(args, "note") },
			Run: func(ctx context.Context, args map[string]any) Outcome {
				return done(memory.Remember(ctx, s.cfg.Memory, str(args, "note")))
			},
		}
	case "forget":
		return &Tool{
			Name:     "forget",
			Rule:     memory.ForgetRule,
			Decl:     text.Tool{Name: "forget", Description: memory.ForgetDescription, Parameters: json.RawMessage(memory.ForgetParameters)},
			Describe: func(args map[string]any) string { return fmt.Sprint(intArg(args, "id", 0)) },
			Run: func(ctx context.Context, args map[string]any) Outcome {
				return done(memory.Forget(ctx, s.cfg.Memory, intArg(args, "id", 0)))
			},
		}
	}
	panic("coding: unknown tool " + name)
}

func decl(s string) text.Tool {
	t, err := text.ParseTool([]byte(s))
	if err != nil {
		panic(err)
	}
	return t
}

func str(args map[string]any, key string) string {
	switch v := args[key].(type) {
	case string:
		return v
	case nil:
		return ""
	default:
		b, _ := json.Marshal(v)
		return string(b)
	}
}

// intArg reads a number the model may have written as a number or as text.
func intArg(args map[string]any, key string, def int) int {
	switch v := args[key].(type) {
	case float64:
		return int(v)
	case string:
		var n int
		if _, err := fmt.Sscanf(strings.TrimSpace(v), "%d", &n); err == nil {
			return n
		}
	}
	return def
}

// resolve finds the file a call names: relative to the working directory, or absolute. A
// small model writes /main.go for main.go; such a path outside the directory is taken as
// relative when that file exists there (or, for a file to create, its directory).
func (c *Config) resolve(path string, create bool) string {
	if !rooted(path) {
		return filepath.Join(c.Dir, path)
	}
	abs := c.absolute(path)
	if c.inside(abs) {
		return abs
	}
	rel := filepath.Join(c.Dir, strings.TrimLeft(path, `/\`))
	if _, err := os.Stat(rel); err == nil {
		return rel
	}
	if st, err := os.Stat(filepath.Dir(rel)); create && err == nil && st.IsDir() {
		return rel
	}
	if p := c.foreignRoot(path, create); p != "" {
		return p
	}
	return abs
}

// outside tells the model to use a relative path.
func outside(path string) string {
	return fmt.Sprintf("%s is outside the working directory; use a path relative to it, like main.go.", path)
}

// inside reports whether the path is in the working directory.
func (c *Config) inside(abs string) bool {
	rel, err := filepath.Rel(c.Dir, abs)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func (s *Session) read(ctx context.Context, args map[string]any) Outcome {
	c := &s.cfg
	path := str(args, "path")
	if path == "" {
		return failed("path is required.")
	}
	abs := c.resolve(path, false)
	info, err := os.Stat(abs)
	switch {
	case errors.Is(err, os.ErrNotExist):
		return failed(c.missing(path))
	case err != nil:
		return failed(err.Error())
	case info.IsDir():
		// its entries, not a refusal: gpt-oss-20b and LFM3-1.7B read directories to look
		// around and spent rounds asking for ls after "is a directory" (2026-12-18)
		return listDir(path, abs)
	}
	data, err := s.files().ReadFile(ctx, abs)
	if err != nil {
		return failed(err.Error())
	}
	s.seen[abs] = true
	if ms, kind, ok, err := mediaOf(ctx, abs, data, c.Frames); err != nil {
		return failed(fmt.Sprintf("%s: %v", path, err))
	} else if ok {
		// shown to the model after the round's results, when it reads it (Session.show)
		return Outcome{Text: fmt.Sprintf("%s is %s (%d KB).", path, kind, (len(data)+1023)/1024), Media: ms}
	}
	if bytes.IndexByte(data[:min(len(data), 8192)], 0) >= 0 {
		return failed(fmt.Sprintf("%s is a binary file.", path))
	}
	if len(data) == 0 {
		return done("(empty file)")
	}
	lines := strings.SplitAfter(string(data), "\n")
	if lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	offset := max(intArg(args, "offset", 1), 1)
	limit := intArg(args, "limit", c.ReadLines)
	if limit <= 0 || limit > c.ReadLines {
		limit = c.ReadLines
	}
	if offset > len(lines) {
		return failed(fmt.Sprintf("%s has %d lines; offset %d is past the end.", path, len(lines), offset))
	}
	end, size := offset-1, 0
	for end < len(lines) && end-(offset-1) < limit {
		if size += len(lines[end]); size > c.ReadBytes && end > offset-1 {
			break
		}
		end++
	}
	out := strings.TrimSuffix(strings.Join(lines[offset-1:end], ""), "\n")
	if len(out) > c.ReadBytes {
		out = out[:c.ReadBytes] + "…"
	}
	switch {
	case end < len(lines):
		out += fmt.Sprintf("\n[Lines %d-%d of %d. Use offset=%d to read on.]", offset, end, len(lines), end+1)
	case offset > 1:
		out += fmt.Sprintf("\n[Lines %d-%d of %d.]", offset, end, len(lines))
	}
	return done(out)
}

func (s *Session) write(ctx context.Context, args map[string]any) Outcome {
	c := &s.cfg
	path, content := str(args, "path"), str(args, "content")
	if path == "" {
		return failed("path is required.")
	}
	abs := c.resolve(path, true)
	if !c.inside(abs) {
		return failed(outside(path))
	}
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return failed(err.Error())
	}
	old, err := s.files().ReadFile(ctx, abs)
	existed := err == nil
	if existed && !s.seen[abs] {
		return failed(fmt.Sprintf("%s exists and you have not read it. Use edit to change it, or read it first.", path))
	}
	if msg := shortcut(path, string(old), content); msg != "" {
		return failed(msg)
	}
	if err := s.files().WriteFile(ctx, abs, []byte(content), 0o644); err != nil {
		return failed(err.Error())
	}
	s.seen[abs] = true
	change := &Change{Path: abs, Old: string(old), New: content, Created: !existed}
	if existed {
		return Outcome{Text: fmt.Sprintf("Replaced %s (%d bytes).", path, len(content)) + syntax(path, content) + jsSyntax(abs), Change: change}
	}
	return Outcome{Text: fmt.Sprintf("Wrote %s (%d bytes).", path, len(content)) + syntax(path, content) + jsSyntax(abs), Change: change}
}

// syntax says, for a result of write and edit, that the file as it is now does not parse, with
// its first errors ("" when it does, or is of a language not known here: Go alone). A small
// model writes a Go file without its package line, or a statement outside a function, and
// says that the work is done: 3 of Gemma 4 E2B's 9 tasks that ended with a file that did not
// build. Without a check (Config.Check) nothing else tells it.
func syntax(path, content string) string {
	if filepath.Ext(path) != ".go" {
		return ""
	}
	_, err := parser.ParseFile(token.NewFileSet(), filepath.Base(path), content, parser.SkipObjectResolution)
	if err == nil {
		return ""
	}
	var lines []string
	if list, ok := err.(scanner.ErrorList); ok {
		for _, e := range list[:min(len(list), 3)] {
			lines = append(lines, e.Error())
		}
	} else {
		lines = []string{err.Error()}
	}
	return "\nThe file is not valid Go now; fix it before anything else:\n" + strings.Join(lines, "\n")
}

func (s *Session) edit(ctx context.Context, args map[string]any) Outcome {
	c := &s.cfg
	path, old, new := str(args, "path"), str(args, "old"), str(args, "new")
	switch {
	case path == "":
		return failed("path is required.")
	case old == "":
		return failed("old is empty: copy the text to replace from the file.")
	}
	abs := c.resolve(path, false)
	if !c.inside(abs) {
		return failed(outside(path))
	}
	info, err := os.Stat(abs)
	if errors.Is(err, os.ErrNotExist) {
		return failed(c.missing(path) + " Use write to create a file.")
	} else if err != nil {
		return failed(err.Error())
	}
	if !s.seen[abs] {
		return failed(fmt.Sprintf("Read %s before editing it.", path))
	}
	data, err := s.files().ReadFile(ctx, abs)
	if err != nil {
		return failed(err.Error())
	}
	text := string(data)
	n := strings.Count(text, old)
	if n == 0 {
		// the blank lines around old are the model's, not the file's
		if o := strings.Trim(old, "\r\n"); o != "" && o != old && strings.Count(text, o) == 1 {
			old, new, n = o, strings.Trim(new, "\r\n"), 1
		}
	}
	i := strings.Index(text, old)
	switch {
	case n == 0:
		return failed(fmt.Sprintf("old was not found in %s.", path) + closestLines(text, old))
	case n > 1:
		// line says which: the occurrence that begins there (or nearest it, 3 lines at most)
		at := occurrenceAt(text, old, intArg(args, "line", 0))
		if at < 0 {
			return failed(s.occursMessage(abs, path, text, old, n))
		}
		i = at
	}
	line := 1 + strings.Count(text[:i], "\n")
	after := text[:i] + new + text[i+len(old):]
	if msg := shortcut(path, text, after); msg != "" {
		return failed(msg)
	}
	if err := s.files().WriteFile(ctx, abs, []byte(after), info.Mode().Perm()); err != nil {
		return failed(err.Error())
	}
	return Outcome{Text: fmt.Sprintf("Edited %s at line %d.", path, line) + syntax(path, after) + jsSyntax(abs), Change: &Change{Path: abs, Old: text, New: after}}
}

func (c *Config) bash(ctx context.Context, args map[string]any) Outcome {
	timeout := c.Timeout
	if n := intArg(args, "timeout", 0); n > 0 {
		timeout = time.Duration(n) * time.Second
	}
	out, _ := c.command(ctx, str(args, "command"), timeout, c.TailLines, c.TailBytes)
	return out
}

// command runs a command of bash or check, confined, and returns the last lines of its output
// (with the first errors of the rest when it failed) and how it ended; ran is false for a
// command not run (empty, or refused by the guards), whose Outcome says why.
func (c *Config) command(ctx context.Context, command string, timeout time.Duration, maxLines, maxBytes int) (o Outcome, ran bool) {
	if strings.TrimSpace(command) == "" {
		return failed("command is required."), false
	}
	command = c.unalias(command)
	if m := cdRe.FindStringSubmatch(command); m != nil {
		// a small model writes cd /tmp && go run main.go for a directory it has not seen
		dir := m[2]
		if home, err := os.UserHomeDir(); err == nil && strings.HasPrefix(dir, "~") {
			dir = home + dir[1:]
		}
		if abs := c.resolve(dir, false); !c.inside(abs) {
			return failed(fmt.Sprintf("Commands run in the current directory, where the files are; do not cd to %s. Run: %s", m[2], strings.TrimSpace(command[len(m[0]):]))), false
		}
	}
	if !c.Unconfined {
		if why := c.outsideChange(command, !Sandboxed()); why != "" {
			return failed(why), false
		}
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	name, flag := shell()
	cmd := exec.CommandContext(ctx, name, flag, command)
	cmd.Dir = c.Dir
	var buf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &buf, &buf
	setGroup(cmd)
	cmd.Cancel = func() error { return killGroup(cmd) }
	cmd.WaitDelay = time.Second
	var err error
	if c.Unconfined {
		err = cmd.Run()
	} else {
		err = c.runConfined(cmd)
	}
	// the directory's absolute path is long and a small model copies it wrong: it is "."
	full := strings.ReplaceAll(buf.String(), c.Dir, ".")
	out, omitted := tail(full, maxLines, maxBytes)
	if omitted > 0 {
		head := fmt.Sprintf("[... %d lines omitted]\n", omitted)
		if errs := firstErrors(full, omitted); err != nil && len(errs) > 0 {
			head = fmt.Sprintf("[... %d lines omitted; the first errors in them:]\n%s\n[...]\n", omitted, strings.Join(errs, "\n"))
		}
		out = head + out
	}
	if strings.TrimSpace(out) == "" {
		out = "(no output)"
	}
	var exit *exec.ExitError
	switch {
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		out += fmt.Sprintf("\n[killed after %d seconds]", int(timeout.Seconds())) + timeoutHint
	case errors.As(err, &exit):
		out += fmt.Sprintf("\n[exit status %d]", exit.ExitCode())
	case err != nil:
		out += fmt.Sprintf("\n[%v]", err)
	}
	return Outcome{Text: out + c.moduleHint(full), Failed: err != nil}, true
}

// missing says that a file does not exist, and what the working directory holds.
func (c *Config) missing(path string) string {
	if files := listing(c.Dir); files != "" {
		return fmt.Sprintf("%s does not exist. The files here are: %s.", path, files)
	}
	return fmt.Sprintf("%s does not exist.", path)
}

// Allowed reports whether a command matches one of the patterns: a pattern is the command
// with * for any text, such as "go *", "ls*" or "git status". Each part of a command joined
// with &&, ||, ; or | must match, so that "ls; rm -rf ." is not let through by "ls*".
func Allowed(command string, patterns []string) bool {
	if len(patterns) == 0 {
		return false
	}
	parts := splitRe.Split(command, -1)
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		ok := false
		for _, p := range patterns {
			if glob(strings.TrimSpace(p), part) {
				ok = true
				break
			}
		}
		if !ok {
			return false
		}
	}
	return true
}

// splitRe separates the commands of a line.
var splitRe = regexp.MustCompile(`&&|\|\|?|;|\n`)

// glob matches s against a pattern whose * stands for any text.
func glob(pattern, s string) bool {
	pieces := strings.Split(pattern, "*")
	if len(pieces) == 1 {
		return pattern == s
	}
	if !strings.HasPrefix(s, pieces[0]) {
		return false
	}
	s = s[len(pieces[0]):]
	for _, piece := range pieces[1 : len(pieces)-1] {
		i := strings.Index(s, piece)
		if i < 0 {
			return false
		}
		s = s[i+len(piece):]
	}
	return strings.HasSuffix(s, pieces[len(pieces)-1])
}

// cdRe matches a command that begins by changing the directory: cd DIR && ..., cd "DIR"; ...
var cdRe = regexp.MustCompile(`^\s*cd\s+("?)([^\s"&;|]+)"?\s*(&&|;)\s*`)

// tail keeps the last lines of an output, at most maxLines and about maxBytes, and says how
// many lines it dropped.
func tail(s string, maxLines, maxBytes int) (string, int) {
	s = strings.TrimRight(s, "\n")
	if s == "" {
		return "", 0
	}
	lines := strings.Split(s, "\n")
	keep, size := 0, 0
	for i := len(lines) - 1; i >= 0 && keep < maxLines; i-- {
		if size += len(lines[i]) + min(keep, 1); size > maxBytes && keep > 0 {
			break
		}
		keep++
	}
	out := strings.Join(lines[len(lines)-keep:], "\n")
	if len(out) > maxBytes {
		out = "…" + out[len(out)-maxBytes:]
	}
	return out, len(lines) - keep
}

// errorRe matches a line of a compiler's or a test runner's error: gcc, clang, rustc, tsc
// (error: and error[E0425]:), go (file.go:3:5: undefined: x), javac, a Python traceback's last
// line.
var errorRe = regexp.MustCompile(`(?i)\berror(\[\w+\])?:|^\S+\.go:\d+:\d+: |cannot find symbol|undefined reference|^\s*\w*(Syntax|Indentation|Type|Name|Attribute|Import)Error\b|^panic: |^--- FAIL: `)

// firstErrors picks up to three error lines from the first omitted lines of a command's
// output, which tail drops: a build prints the error that caused the others first, and a
// small model fixes the last one it sees (after parmanu's outputHeader).
func firstErrors(output string, omitted int) []string {
	lines := strings.Split(strings.TrimRight(output, "\n"), "\n")
	var out []string
	for _, l := range lines[:min(omitted, len(lines))] {
		l = strings.TrimSpace(l)
		if l == "" || len(l) > 300 || !errorRe.MatchString(l) || slices.Contains(out, l) {
			continue
		}
		if out = append(out, l); len(out) == 3 {
			break
		}
	}
	return out
}

// search runs the search tool: the results formatted for the model, or what went wrong.
func (c *Config) search(ctx context.Context, args map[string]any) Outcome {
	query := strings.Join(strings.Fields(str(args, "query")), " ")
	if query == "" {
		return failed("query is required.")
	}
	results, err := c.Search.Search(ctx, query, c.Results)
	switch {
	case err != nil:
		return failed("The search failed: " + err.Error())
	case len(results) == 0:
		return done(fmt.Sprintf("No results for %q. Try other words: the name of the thing asked about.", query))
	}
	return done(Format(results))
}

// fetch runs the fetch tool: the page as text, or what went wrong.
func (c *Config) fetch(ctx context.Context, args map[string]any) Outcome {
	u := strings.TrimSpace(str(args, "url"))
	if u == "" {
		return failed("url is required.")
	}
	if !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
		return failed("url must begin with http:// or https://: copy it from a search result.")
	}
	text, err := Fetch(ctx, nil, u, c.FetchChars)
	if err != nil {
		return failed("The page could not be read: " + err.Error())
	}
	return done(text)
}

// runConfined runs a command where it may write beneath the working directory, a TMPDIR of its
// own (removed after it), the Go caches and Config.Writable alone, where the system allows that
// (Sandboxed); elsewhere as it is.
func (c *Config) runConfined(cmd *exec.Cmd) error {
	if !Sandboxed() {
		return cmd.Run()
	}
	base, err := os.UserCacheDir()
	if err != nil {
		return err
	}
	base = filepath.Join(base, "bonsaiai-agent")
	if err := os.MkdirAll(base, 0o700); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(base, "tmp-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	cmd.Env = append(os.Environ(), "TMPDIR="+tmp, "TMP="+tmp, "TEMP="+tmp)
	writable := append([]string{c.Dir, tmp}, goCaches()...)
	if _, err := startConfined(cmd, append(writable, c.Writable...)); err != nil {
		return err
	}
	return cmd.Wait()
}

// goCaches are the Go build and module caches, which go build and go test write.
func goCaches() []string {
	var out []string
	if d := os.Getenv("GOCACHE"); d != "" {
		out = append(out, d)
	} else if d, err := os.UserCacheDir(); err == nil {
		out = append(out, filepath.Join(d, "go-build"))
	}
	switch {
	case os.Getenv("GOMODCACHE") != "":
		out = append(out, os.Getenv("GOMODCACHE"))
	case os.Getenv("GOPATH") != "":
		out = append(out, filepath.Join(strings.Split(os.Getenv("GOPATH"), string(os.PathListSeparator))[0], "pkg", "mod"))
	default:
		if home, err := os.UserHomeDir(); err == nil {
			out = append(out, filepath.Join(home, "go", "pkg", "mod"))
		}
	}
	return out
}
