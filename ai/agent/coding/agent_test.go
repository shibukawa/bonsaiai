package coding

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// script is a model that answers from a list, and remembers what it was asked.
type script struct {
	answers []text.Answer
	seen    [][]text.Message
	tools   []int // tools offered in each request
	context int
}

func (s *script) Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	s.seen = append(s.seen, slices.Clone(msgs))
	s.tools = append(s.tools, len(o.Tools))
	if len(s.answers) == 0 {
		return text.Answer{}, errors.New("the script has ended")
	}
	a := s.answers[0]
	s.answers = s.answers[1:]
	if fn != nil {
		fn(text.Delta{Reasoning: a.Reasoning, Text: a.Text})
	}
	if a.Raw == "" {
		a.Raw = "generated"
	}
	a.Prompt = "prompt"
	if a.Stats.Generated == 0 {
		a.Stats.Generated = 1
	}
	if a.Finish == "" {
		a.Finish = "stop"
	}
	return a, nil
}

// Count charges 4 tokens a message and a token per 4 characters.
func (s *script) Count(ctx context.Context, msgs []text.Message, o text.ChatOptions) (int, error) {
	n := 0
	for _, m := range msgs {
		n += 4 + len(m.Text)/4
	}
	return n, nil
}

func (s *script) Context() int {
	if s.context == 0 {
		return 1 << 20
	}
	return s.context
}

func call(name string, args map[string]any) text.ToolCall {
	b, _ := json.Marshal(args)
	return text.ToolCall{ID: "call_" + name, Name: name, Arguments: string(b)}
}

func calls(cs ...text.ToolCall) text.Answer { return text.Answer{Reasoning: "hmm", ToolCalls: cs} }

func said(s string) text.Answer { return text.Answer{Reasoning: "hmm", Text: s} }

func skipShell(t *testing.T) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("the test uses sh")
	}
}

const mainGo = "package main\n\nimport \"fmt\"\n\nfunc add(a, b int) int {\n\treturn a - b\n}\n\nfunc main() {\n\tfmt.Println(add(2, 3))\n}\n"

func project(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "main.go"), []byte(mainGo), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// A task runs read, edit and bash in turn and ends with the answer; the tool results go back
// with the call's id, the thinking of earlier rounds is dropped, and the file is changed.
func TestRun(t *testing.T) {
	skipShell(t)
	dir := project(t)
	m := &script{answers: []text.Answer{
		calls(call("read", map[string]any{"path": "main.go"})),
		calls(call("edit", map[string]any{"path": "main.go", "old": "return a - b", "new": "return a + b"})),
		calls(call("bash", map[string]any{"command": "grep -n 'a + b' main.go"})),
		said("Fixed add."),
	}}
	s, err := New(m, Config{Dir: dir, Think: true})
	if err != nil {
		t.Fatal(err)
	}
	var log []string
	ev := Events{
		Call:   func(c Call) { log = append(log, c.ID+" "+c.Name+" "+c.What) },
		Result: func(c Call, o Outcome) { log = append(log, "= "+strings.SplitN(o.Text, "\n", 2)[0]) },
	}
	got, err := s.Run(context.Background(), "fix add", ev)
	if err != nil || got != "Fixed add." {
		t.Fatalf("Run = %q, %v", got, err)
	}
	want := []string{"call_1 read main.go", "= package main", "call_2 edit main.go", "= Edited main.go at line 6.", "call_3 bash grep -n 'a + b' main.go", "= 6:\treturn a + b"}
	if !slices.Equal(log, want) {
		t.Errorf("events %q\nwant   %q", log, want)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "main.go")); !strings.Contains(string(b), "return a + b") {
		t.Errorf("main.go not edited:\n%s", b)
	}
	last := m.seen[3]
	if len(last) != 8 {
		t.Fatalf("%d messages in the last request, want 8", len(last))
	}
	for i, role := range []string{"system", "user", "assistant", "tool", "assistant", "tool", "assistant", "tool"} {
		if last[i].Role != role {
			t.Errorf("message %d is %s, want %s", i, last[i].Role, role)
		}
	}
	if last[3].ToolCallID != "call_read" || last[3].Name != "read" || !strings.Contains(last[3].Text, "return a - b") {
		t.Errorf("tool message %+v", last[3])
	}
	if last[2].Reasoning != "" || last[2].Text != "" || len(last[2].ToolCalls) != 1 {
		t.Errorf("assistant message %+v", last[2])
	}
	if msgs := s.Messages(); len(msgs) != 9 || msgs[8].Text != "Fixed add." {
		t.Errorf("%d messages after the task", len(msgs))
	}
	s.Reset()
	if len(s.Messages()) != 1 {
		t.Error("Reset kept messages")
	}
}

// -keep-thinking keeps the reasoning of the rounds of a task.
func TestKeepThinking(t *testing.T) {
	m := &script{answers: []text.Answer{calls(call("read", map[string]any{"path": "none"})), said("done")}}
	s, err := New(m, Config{Dir: t.TempDir(), KeepThinking: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Run(context.Background(), "task", Events{}); err != nil {
		t.Fatal(err)
	}
	if r := m.seen[1][2].Reasoning; r != "hmm" {
		t.Errorf("reasoning %v", r)
	}
}

func sess(t *testing.T, cfg Config) *Session {
	t.Helper()
	s, err := New(&script{}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// run makes one call in a fresh session.
func run(t *testing.T, cfg Config, tc text.ToolCall) string {
	t.Helper()
	out, _ := sess(t, cfg).call(context.Background(), tc, Events{})
	return out
}

func TestEdit(t *testing.T) {
	dir := project(t)
	s := sess(t, Config{Dir: dir})
	edit := func(old, new string) string {
		out, _ := s.call(context.Background(), call("edit", map[string]any{"path": "main.go", "old": old, "new": new}), Events{})
		return out
	}
	// a file is read before it is edited
	if got := edit("return a - b", "x"); got != "Read main.go before editing it." {
		t.Errorf("unread: %q", got)
	}
	if got, _ := s.call(context.Background(), call("read", map[string]any{"path": "main.go"}), Events{}); !strings.HasPrefix(got, "package main") {
		t.Fatalf("read: %q", got)
	}
	if got := edit("return a * b", "x"); !strings.Contains(got, "was not found") {
		t.Errorf("missing: %q", got)
	}
	if got := edit("a", "x"); !strings.Contains(got, "occurs") || !strings.Contains(got, "times") {
		t.Errorf("ambiguous: %q", got)
	}
	// blank lines around old that the file does not have
	if got := edit("\n\nreturn a - b\n\n", "\nreturn a + b\n"); got != "Edited main.go at line 6." {
		t.Errorf("trimmed: %q", got)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "main.go")); string(b) != strings.Replace(mainGo, "a - b", "a + b", 1) {
		t.Errorf("file:\n%s", b)
	}
	if got := edit("", "x"); !strings.Contains(got, `has no "old"`) || !strings.Contains(got, "call edit again") {
		t.Errorf("empty: %q", got)
	}
	if got, _ := s.call(context.Background(), call("edit", map[string]any{"path": "../x.go", "old": "a", "new": "b"}), Events{}); !strings.Contains(got, "outside") {
		t.Errorf("outside: %q", got)
	}
	if got, _ := s.call(context.Background(), call("edit", map[string]any{"path": "none.go", "old": "a", "new": "b"}), Events{}); got != "none.go does not exist. The files here are: main.go. Use write to create a file." {
		t.Errorf("missing file: %q", got)
	}
	s.Reset()
	if got := edit("a + b", "a - b"); got != "Read main.go before editing it." {
		t.Errorf("after Reset: %q", got)
	}
}

// A small model writes /main.go for main.go: a path outside the directory names the file
// there when it exists, or a new file in a directory that exists.
func TestSlashPaths(t *testing.T) {
	dir := project(t)
	s := sess(t, Config{Dir: dir})
	do := func(name string, args map[string]any) string {
		out, _ := s.call(context.Background(), call(name, args), Events{})
		return out
	}
	if got := do("read", map[string]any{"path": "/main.go"}); !strings.HasPrefix(got, "package main") {
		t.Errorf("read: %q", got)
	}
	if got := do("edit", map[string]any{"path": "main.go", "old": "a - b", "new": "a + b"}); got != "Edited main.go at line 6." {
		t.Errorf("edit after reading /main.go: %q", got)
	}
	if got := do("write", map[string]any{"path": "/new.txt", "content": "x"}); got != "Wrote /new.txt (1 bytes)." {
		t.Errorf("write: %q", got)
	}
	if _, err := os.Stat(filepath.Join(dir, "new.txt")); err != nil {
		t.Error("new.txt not in the directory")
	}
	if got := do("write", map[string]any{"path": "/no/such/dir/x.txt", "content": "x"}); !strings.Contains(got, "outside the working directory; use a path relative") {
		t.Errorf("write elsewhere: %q", got)
	}
	if got := do("read", map[string]any{"path": "/no-such-file-zzz"}); got != "/no-such-file-zzz does not exist. The files here are: main.go, new.txt." {
		t.Errorf("read elsewhere: %q", got)
	}
}

func TestWrite(t *testing.T) {
	dir := t.TempDir()
	s := sess(t, Config{Dir: dir})
	write := func(path, content string) string {
		out, _ := s.call(context.Background(), call("write", map[string]any{"path": path, "content": content}), Events{})
		return out
	}
	if got := write("a/b.txt", "hi\n"); got != "Wrote a/b.txt (3 bytes)." {
		t.Errorf("write: %q", got)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "a", "b.txt")); string(b) != "hi\n" {
		t.Errorf("content %q", b)
	}
	// a file it wrote is known; one it has not read is not overwritten
	if got := write("a/b.txt", "yo"); got != "Replaced a/b.txt (2 bytes)." {
		t.Errorf("rewrite: %q", got)
	}
	if got := run(t, Config{Dir: dir}, call("write", map[string]any{"path": "a/b.txt", "content": "zz"})); got != "a/b.txt exists and you have not read it. Use edit to change it, or read it first." {
		t.Errorf("unread rewrite: %q", got)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "a", "b.txt")); string(b) != "yo" {
		t.Errorf("content after refusal %q", b)
	}
	if got := write(filepath.Join(dir, "..", "x"), ""); !strings.Contains(got, "outside") {
		t.Errorf("outside: %q", got)
	}
}

func TestRead(t *testing.T) {
	dir := t.TempDir()
	var lines []string
	for i := 1; i <= 10; i++ {
		lines = append(lines, fmt.Sprintf("line %d", i))
	}
	if err := os.WriteFile(filepath.Join(dir, "f.txt"), []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "bin"), []byte("a\x00b"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := Config{Dir: dir, ReadLines: 4}
	read := func(args map[string]any) string { return run(t, cfg, call("read", args)) }
	if got, want := read(map[string]any{"path": "f.txt"}), "line 1\nline 2\nline 3\nline 4\n[Lines 1-4 of 10. Use offset=5 to read on.]"; got != want {
		t.Errorf("read:\n%q\nwant %q", got, want)
	}
	// offset as text, limit over the cap
	if got, want := read(map[string]any{"path": "f.txt", "offset": "8", "limit": 100}), "line 8\nline 9\nline 10\n[Lines 8-10 of 10.]"; got != want {
		t.Errorf("offset:\n%q\nwant %q", got, want)
	}
	if got, want := read(map[string]any{"path": "f.txt", "offset": 2, "limit": 2}), "line 2\nline 3\n[Lines 2-3 of 10. Use offset=4 to read on.]"; got != want {
		t.Errorf("limit:\n%q\nwant %q", got, want)
	}
	if got := read(map[string]any{"path": "f.txt", "offset": 11}); !strings.Contains(got, "past the end") {
		t.Errorf("past: %q", got)
	}
	if got := read(map[string]any{"path": "bin"}); got != "bin is a binary file." {
		t.Errorf("binary: %q", got)
	}
	if got := read(map[string]any{"path": "."}); !strings.Contains(got, "directory") {
		t.Errorf("dir: %q", got)
	}
	if got := read(map[string]any{"path": "none"}); got != "none does not exist. The files here are: bin, f.txt." {
		t.Errorf("missing: %q", got)
	}
	// a byte limit cuts between lines
	cfg.ReadLines, cfg.ReadBytes = 200, 15
	if got, want := read(map[string]any{"path": "f.txt"}), "line 1\nline 2\n[Lines 1-2 of 10. Use offset=3 to read on.]"; got != want {
		t.Errorf("bytes:\n%q\nwant %q", got, want)
	}
}

func TestBash(t *testing.T) {
	skipShell(t)
	dir := t.TempDir()
	cfg := Config{Dir: dir, TailLines: 2}
	bash := func(args map[string]any) string { return run(t, cfg, call("bash", args)) }
	if got := bash(map[string]any{"command": "printf 'a\\nb\\nc\\nd\\n'"}); got != "[... 2 lines omitted]\nc\nd" {
		t.Errorf("tail: %q", got)
	}
	// a failing command's first errors, cut by the tail, come before it; a passing one's do not
	want := "[... 3 lines omitted; the first errors in them:]\nmain.go:3:5: undefined: x\n[...]\nc\nd\n[exit status 1]"
	if got := bash(map[string]any{"command": "printf 'main.go:3:5: undefined: x\\nb\\nmain.go:3:5: undefined: x\\nc\\nd\\n'; exit 1"}); got != want {
		t.Errorf("first errors: %q", got)
	}
	if got := bash(map[string]any{"command": "printf 'error: x\\nb\\nc\\nd\\n'"}); got != "[... 2 lines omitted]\nc\nd" {
		t.Errorf("first errors of a command that passed: %q", got)
	}
	if got := bash(map[string]any{"command": "echo oops >&2; exit 3"}); got != "oops\n[exit status 3]" {
		t.Errorf("exit: %q", got)
	}
	if got := bash(map[string]any{"command": "true"}); got != "(no output)" {
		t.Errorf("silent: %q", got)
	}
	t0 := time.Now()
	if got := bash(map[string]any{"command": "echo start; sleep 20", "timeout": 1}); got != "start\n[killed after 1 seconds]"+timeoutHint {
		t.Errorf("timeout: %q", got)
	}
	if d := time.Since(t0); d > 5*time.Second {
		t.Errorf("the timeout took %v", d)
	}
	if got := bash(map[string]any{}); !strings.Contains(got, `The bash call has no "command"`) || !strings.Contains(got, `The tool works: call bash again with its arguments, as {"command": "ls"}`) {
		t.Errorf("no command: %q", got)
	}
	// the directory's path is "." in outputs, and cd elsewhere is refused with the rest to run
	if got := bash(map[string]any{"command": "pwd"}); got != "." {
		t.Errorf("pwd: %q", got)
	}
	for _, cmd := range []string{"cd /tmp && go run main.go", `cd "/tmp/x" ; go run main.go`, "cd ~ && go run main.go  # comment"} {
		if got := bash(map[string]any{"command": cmd}); !strings.HasPrefix(got, "Commands run in the current directory") || !strings.Contains(got, "Run: go run main.go") {
			t.Errorf("%s: %q", cmd, got)
		}
	}
	if err := os.Mkdir(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got := bash(map[string]any{"command": "cd sub && pwd"}); got != "./sub" {
		t.Errorf("cd inside: %q", got)
	}
	if got := bash(map[string]any{"command": "cd " + dir + " && echo here"}); got != "here" {
		t.Errorf("cd to the directory itself: %q", got)
	}
}

func TestTail(t *testing.T) {
	for _, tc := range []struct {
		in           string
		lines, bytes int
		want         string
		wantOmitted  int
	}{
		{"", 10, 100, "", 0},
		{"a\nb\nc\n", 10, 100, "a\nb\nc", 0},
		{"a\nb\nc\n", 2, 100, "b\nc", 1},
		{"aaaa\nbbbb\ncccc", 10, 9, "bbbb\ncccc", 1},
		{"aaaa\nbbbbbbbbbbbb", 10, 5, "…bbbbb", 1},
	} {
		got, omitted := tail(tc.in, tc.lines, tc.bytes)
		if got != tc.want || omitted != tc.wantOmitted {
			t.Errorf("tail(%q, %d, %d) = %q, %d; want %q, %d", tc.in, tc.lines, tc.bytes, got, omitted, tc.want, tc.wantOmitted)
		}
	}
}

// Old tool results are folded to their first line when the conversation outgrows the context,
// the latest Keep stay whole, and a conversation that does not fit even so is an error.
func TestBudget(t *testing.T) {
	dir := t.TempDir()
	long := strings.Repeat("0123456789\n", 20) // 220 bytes: 59 tokens a result
	if err := os.WriteFile(filepath.Join(dir, "f.txt"), []byte(long), 0o644); err != nil {
		t.Fatal(err)
	}
	// the same file three times, each call a little different so that none counts as a repeat
	read := func(limit int) text.Answer {
		return calls(call("read", map[string]any{"path": "f.txt", "limit": limit}))
	}
	// system (about 300 tokens) + 3 whole results (177) is over 420; folding 2 brings it under
	m := &script{context: 520, answers: []text.Answer{read(100), read(101), read(102), said("ok")}}
	s, err := New(m, Config{Dir: dir, Reserve: 100, Keep: 1})
	if err != nil {
		t.Fatal(err)
	}
	if n, _ := s.Count(context.Background()); n > 320 {
		t.Fatalf("the system prompt takes %d tokens", n)
	}
	if _, err := s.Run(context.Background(), "read it", Events{}); err != nil {
		t.Fatal(err)
	}
	last := m.seen[3]
	var tools []string
	for _, msg := range last {
		if msg.Role == "tool" {
			tools = append(tools, msg.Text)
		}
	}
	if len(tools) != 3 {
		t.Fatalf("%d tool messages", len(tools))
	}
	folded := "0123456789\n[... 19 more lines omitted]"
	if tools[0] != folded || tools[1] != folded {
		t.Errorf("old results not folded: %q, %q", tools[0], tools[1])
	}
	if !strings.HasPrefix(tools[2], long[:50]) {
		t.Errorf("the latest result was folded: %q", tools[2])
	}
	if n, _ := s.Count(context.Background()); n > 420 {
		t.Errorf("%d tokens after folding", n)
	}

	m = &script{context: 150, answers: []text.Answer{read(100), read(101), said("ok")}}
	s, err = New(m, Config{Dir: dir, Reserve: 10, Keep: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Run(context.Background(), "read it", Events{}); !errors.Is(err, text.ErrContext) {
		t.Errorf("err = %v, want ErrContext", err)
	}
}

func TestUnknownTool(t *testing.T) {
	m := &script{answers: []text.Answer{calls(call("grep", map[string]any{"pattern": "x"})), said("ok")}}
	s, err := New(m, Config{Dir: t.TempDir(), Tools: []string{"read", "bash"}})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), "task", Events{}); err != nil || got != "ok" {
		t.Fatal(got, err)
	}
	if got := m.seen[1][3].Text; got != `There is no tool "grep". The tools are read, bash.` {
		t.Errorf("tool message %q", got)
	}
	if _, err := New(m, Config{Tools: []string{"grep"}}); err == nil {
		t.Error("New took a tool that does not exist")
	}
}

func TestBadArguments(t *testing.T) {
	tc := call("read", nil)
	tc.Arguments = "{not json"
	m := &script{answers: []text.Answer{{ToolCalls: []text.ToolCall{tc}}, said("ok")}}
	s, err := New(m, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Run(context.Background(), "task", Events{}); err != nil {
		t.Fatal(err)
	}
	if got := m.seen[1][3].Text; !strings.HasPrefix(got, "The arguments are not a JSON object") {
		t.Errorf("tool message %q", got)
	}
}

func TestSteps(t *testing.T) {
	// three different calls, then the rounds run out: a request without tools asks for the answer
	reads := func(path string) text.Answer { return calls(call("read", map[string]any{"path": path})) }
	m := &script{answers: []text.Answer{reads("a"), reads("b"), said("I looked at a and b."), said("never")}}
	s, err := New(m, Config{Dir: t.TempDir(), Steps: 2})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), "task", Events{}); err != nil || got != "I looked at a and b." {
		t.Errorf("Run = %q, %v", got, err)
	}
	if len(m.seen) != 3 || m.tools[2] != 0 {
		t.Errorf("%d requests, tools %v", len(m.seen), m.tools)
	}
	m = &script{answers: []text.Answer{reads("a"), reads("b"), reads("c")}}
	s, _ = New(m, Config{Dir: t.TempDir(), Steps: 2})
	if _, err := s.Run(context.Background(), "task", Events{}); !errors.Is(err, ErrSteps) {
		t.Errorf("err = %v, want ErrSteps", err)
	}
}

// A model that writes its final answer and adds a call anyway, round after round, ends the
// task at the second answer, without its calls.
func TestRepeatedAnswer(t *testing.T) {
	skipShell(t)
	answer := "Fixed the bug in main.go: the add function returned a - b instead of a + b, so add(2, 3) gave -1; it now returns a + b and prints 5."
	first := text.Answer{Text: answer, ToolCalls: []text.ToolCall{call("bash", map[string]any{"command": "echo done"})}}
	second := text.Answer{Text: strings.Replace(answer, "Fixed", "I fixed", 1), ToolCalls: []text.ToolCall{call("bash", map[string]any{"command": "echo complete"})}}
	m := &script{answers: []text.Answer{first, second, said("never")}}
	s, err := New(m, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Run(context.Background(), "task", Events{})
	if err != nil || got != second.Text {
		t.Fatalf("Run = %q, %v", got, err)
	}
	if len(m.seen) != 2 {
		t.Errorf("%d requests, want 2", len(m.seen))
	}
	msgs := s.Messages()
	if last := msgs[len(msgs)-1]; last.Role != "assistant" || len(last.ToolCalls) != 0 {
		t.Errorf("last message %+v", last)
	}
	// a short remark before a call is not a final answer
	m = &script{answers: []text.Answer{
		{Text: "Let me look.", ToolCalls: []text.ToolCall{call("read", map[string]any{"path": "a"})}},
		{Text: "Let me look.", ToolCalls: []text.ToolCall{call("read", map[string]any{"path": "b"})}},
		said("ok"),
	}}
	s, _ = New(m, Config{Dir: t.TempDir()})
	if got, err := s.Run(context.Background(), "task", Events{}); err != nil || got != "ok" {
		t.Errorf("Run = %q, %v", got, err)
	}
}

// The same call twice in a row is answered with a hint instead of being run; a third time
// ends the task.
func TestRepeatedCall(t *testing.T) {
	dir := project(t)
	read := calls(call("read", map[string]any{"path": "main.go"}))
	m := &script{answers: []text.Answer{read, read, said("ok")}}
	s, err := New(m, Config{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), "task", Events{}); err != nil || got != "ok" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	if got := m.seen[2][5].Text; got != nudge {
		t.Errorf("second result %q", got)
	}
	if got := m.seen[2][3].Text; !strings.HasPrefix(got, "package main") {
		t.Errorf("first result %q", got)
	}
	// the third time, a request without tools asks for the answer
	m = &script{answers: []text.Answer{read, read, {Text: "stuck", ToolCalls: read.ToolCalls}, said("I read main.go."), said("never")}}
	s, _ = New(m, Config{Dir: dir})
	if got, err := s.Run(context.Background(), "task", Events{}); err != nil || got != "I read main.go." {
		t.Errorf("Run = %q, %v", got, err)
	}
	if len(m.seen) != 4 || m.tools[3] != 0 || m.tools[2] != 4 {
		t.Errorf("%d requests, tools %v", len(m.seen), m.tools)
	}
	if last := m.seen[3][len(m.seen[3])-1]; last.Role != "user" || last.Text != closing {
		t.Errorf("closing request ends with %+v", last)
	}
	// and when that gives nothing, ErrLoop
	m = &script{answers: []text.Answer{read, read, read, said("")}}
	s, _ = New(m, Config{Dir: dir})
	if got, err := s.Run(context.Background(), "task", Events{}); !errors.Is(err, ErrLoop) || got != "" {
		t.Errorf("Run = %q, %v", got, err)
	}
}

func TestSimilar(t *testing.T) {
	long := "Fixed the bug in main.go: the add function returned a minus b instead of a plus b, so calling it with two and three gave minus one; it now returns the sum and prints five as expected."
	for _, tc := range []struct {
		a, b string
		want bool
	}{
		{"", "", false},
		{"short answer", "short answer", false},
		{long, long, true},
		{long + " Let me know if you need anything else!", long, true},
		{strings.Replace(long, "Fixed", "I fixed", 1), long, true},
		{long, "The tests pass now. I changed the loop in parse.go to stop at the first blank line, added a case for an empty input, and removed the unused helper that the linter complained about yesterday.", false},
	} {
		if got := similar(tc.a, tc.b); got != tc.want {
			t.Errorf("similar(%q, %q) = %v", tc.a, tc.b, got)
		}
	}
}

func TestCut(t *testing.T) {
	m := &cut{script{answers: []text.Answer{said("half an")}}}
	s, err := New(m, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), "task", Events{}); !errors.Is(err, ErrCut) || got != "half an" {
		t.Errorf("Run = %q, %v", got, err)
	}
}

// write and edit say that a Go file does not parse as it is now, with the first errors; other
// files and Go that parses get no such line.
func TestSyntax(t *testing.T) {
	dir := t.TempDir()
	m := &script{answers: []text.Answer{
		calls(call("write", map[string]any{"path": "a.go", "content": "type T int\n"})),
		calls(call("edit", map[string]any{"path": "a.go", "old": "type T int", "new": "package a\n\nx := 1"})),
		calls(call("edit", map[string]any{"path": "a.go", "old": "x := 1", "new": "var x = 1"})),
		calls(call("write", map[string]any{"path": "a.txt", "content": "type T int\n"})),
		said("done"),
	}}
	s, err := New(m, Config{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Run(context.Background(), "task", Events{}); err != nil {
		t.Fatal(err)
	}
	for i, want := range []string{
		"Wrote a.go (11 bytes).\nThe file is not valid Go now; fix it before anything else:\na.go:1:1: expected 'package', found 'type'",
		"Edited a.go at line 1.\nThe file is not valid Go now; fix it before anything else:\na.go:3:1: expected declaration, found x",
		"Edited a.go at line 3.",
		"Wrote a.txt (11 bytes).",
	} {
		msgs := m.seen[i+1]
		if got := msgs[len(msgs)-1].Text; got != want {
			t.Errorf("result %d: %q, want %q", i, got, want)
		}
	}
}

// cut is a script whose answers end by the token limit.
type cut struct{ script }

func (c *cut) Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	r, err := c.script.Reply(ctx, msgs, o, fn)
	r.Finish = "length"
	return r, err
}

// Allow refuses a tool that writes: it does not run, and the model is told.
func TestAllow(t *testing.T) {
	skipShell(t)
	dir := t.TempDir()
	m := &script{answers: []text.Answer{
		calls(call("bash", map[string]any{"command": "touch made"}), call("read", map[string]any{"path": "none"})),
		said("ok"),
	}}
	var asked []string
	s, err := New(m, Config{Dir: dir, Allow: func(_ context.Context, c Call) bool {
		asked = append(asked, c.Name+" "+c.What)
		return false
	}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Run(context.Background(), "task", Events{}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(asked, []string{"bash touch made"}) {
		t.Errorf("asked %q", asked)
	}
	if _, err := os.Stat(filepath.Join(dir, "made")); err == nil {
		t.Error("the command ran")
	}
	if got := m.seen[1][3].Text; got != "Not allowed by the user." {
		t.Errorf("tool message %q", got)
	}
	if got := m.seen[1][4].Text; !strings.HasPrefix(got, "none does not exist.") {
		t.Errorf("read ran anyway: %q", got)
	}
	// a command on the allow list runs without asking
	m = &script{answers: []text.Answer{calls(call("bash", map[string]any{"command": "touch made"})), said("ok")}}
	asked = nil
	s, _ = New(m, Config{Dir: dir, AllowList: []string{"touch *", "ls*"}, Allow: func(_ context.Context, c Call) bool {
		asked = append(asked, c.Name+" "+c.What)
		return false
	}})
	if _, err := s.Run(context.Background(), "task", Events{}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "made")); err != nil || len(asked) != 0 {
		t.Errorf("allowed command: %v, asked %q", err, asked)
	}
}

func TestAllowed(t *testing.T) {
	patterns := []string{"go *", "ls*", "git status", "cat *"}
	for cmd, want := range map[string]bool{
		"go run main.go":                true,
		"go test ./... && ls -la":       true,
		"ls":                            true,
		"lsof":                          true,
		"git status":                    true,
		"git push":                      false,
		"ls; rm -rf .":                  false,
		"cat main.go | grep add":        false,
		"go run main.go || echo failed": false,
		"  go build  ":                  true,
		"":                              true,
	} {
		if got := Allowed(cmd, patterns); got != want {
			t.Errorf("Allowed(%q) = %v, want %v", cmd, got, want)
		}
	}
	if Allowed("ls", nil) {
		t.Error("no patterns allow nothing")
	}
	if !glob("a*b*c", "aXXbYYc") || glob("a*b*c", "aXXcYYb") || !glob("*", "anything") {
		t.Error("glob")
	}
}

// The thinking budget goes to the model (the engine closes the thinking there), -1 for none,
// and a cut is reported; an answer right after a cut is sent back once.
func TestThinkBudget(t *testing.T) {
	m := &thinker{}
	s, err := New(m, Config{Dir: t.TempDir(), Think: true, ThinkBudget: 10})
	if err != nil {
		t.Fatal(err)
	}
	var notes []string
	got, err := s.Run(context.Background(), "task", Events{Note: func(text string) { notes = append(notes, text) }})
	if err != nil || got != "answer" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	if !slices.Equal(m.budgets, []int{10, 10}) || !slices.Equal(notes, []string{"thinking cut at 10 tokens", "an answer right after the thinking was cut; sent back", "thinking cut at 10 tokens"}) {
		t.Errorf("budgets %v, notes %q", m.budgets, notes)
	}
	m = &thinker{}
	s, _ = New(m, Config{Dir: t.TempDir(), Think: true, ThinkBudget: -1})
	notes = nil
	if got, err := s.Run(context.Background(), "task", Events{Note: func(text string) { notes = append(notes, text) }}); err != nil || got != "answer" || !slices.Equal(m.budgets, []int{-1}) || len(notes) != 0 {
		t.Errorf("Run = %q, %v, budgets %v, notes %q", got, err, m.budgets, notes)
	}
	m = &thinker{}
	s, _ = New(m, Config{Dir: t.TempDir(), Think: true})
	s.Run(context.Background(), "task", Events{})
	if !slices.Equal(m.budgets, []int{1024}) {
		t.Errorf("default budget %v", m.budgets)
	}
}

// thinker thinks for 50 tokens and answers; a budget under that cuts the thinking, as the
// engine does.
type thinker struct {
	script
	budgets []int
}

func (m *thinker) Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	budget := o.ThinkBudget
	m.budgets = append(m.budgets, budget)
	n, cut := 50, false
	if budget > 0 && budget < n {
		n, cut = budget, true
	}
	a := text.Answer{Reasoning: strings.Repeat("hm ", n), Text: "answer", Finish: "stop", Stats: text.Stats{Generated: n + 1, ThinkCut: cut}}
	if fn != nil {
		fn(text.Delta{Reasoning: a.Reasoning, Text: a.Text})
	}
	return a, nil
}

// A cancelled task leaves no trace in the conversation.
func TestCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	m := &stopper{script: script{answers: []text.Answer{calls(call("read", map[string]any{"path": "x"})), said("ok")}}, cancel: cancel}
	s, err := New(m, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Run(ctx, "task", Events{}); !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v", err)
	}
	if len(s.Messages()) != 1 {
		t.Errorf("%d messages after the cancelled task", len(s.Messages()))
	}
}

// stopper cancels the context after its first answer.
type stopper struct {
	script
	cancel context.CancelFunc
}

func (s *stopper) Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	c, err := s.script.Reply(ctx, msgs, o, fn)
	s.cancel()
	return c, err
}

func TestDump(t *testing.T) {
	dump := t.TempDir()
	m := &script{answers: []text.Answer{said("ok")}}
	s, err := New(m, Config{Dir: t.TempDir(), Dump: dump})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Run(context.Background(), "task", Events{}); err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob(filepath.Join(dump, "agent-*-001.json"))
	if len(files) != 1 {
		t.Fatalf("dumped %v", files)
	}
	var d struct {
		Messages  []text.Message
		Prompt    string
		Generated string
	}
	b, _ := os.ReadFile(files[0])
	if err := json.Unmarshal(b, &d); err != nil || len(d.Messages) != 2 || d.Prompt != "prompt" || d.Generated != "generated" {
		t.Errorf("dump %s: %v", b, err)
	}
}

// fakeSearch is a Searcher that remembers its queries.
type fakeSearch struct {
	queries []string
	results []Result
	err     error
}

func (f *fakeSearch) Search(ctx context.Context, q string, n int) ([]Result, error) {
	f.queries = append(f.queries, q)
	if q == "x" {
		return nil, nil // nothing is found for x
	}
	return f.results[:min(n, len(f.results))], f.err
}

func (f *fakeSearch) About() string { return "the test index" }

var fuji = []Result{{"富士山 - Wikipedia", "https://ja.wikipedia.org/wiki/富士山", "富士山は日本の活火山。標高は3776.12 m。"}}

// With search as the only tool the prompt is an assistant's, the declaration says what is
// searched, and a call returns the results formatted; no results and a failure are told.
func TestSearchTool(t *testing.T) {
	fs := &fakeSearch{results: fuji}
	m := &script{answers: []text.Answer{
		calls(call("search", map[string]any{"query": " 富士山  高さ "})),
		calls(call("search", map[string]any{"query": "x"})),
		calls(call("search", map[string]any{})),
		said("3,776 m です。"),
	}}
	s, err := New(m, Config{Dir: t.TempDir(), Tools: []string{"search"}, Search: fs, Results: 3})
	if err != nil {
		t.Fatal(err)
	}
	sys := s.System()
	if !strings.HasPrefix(sys, SearchSystem) || strings.Contains(sys, "Paths are relative") || strings.Contains(sys, "Files in the current directory") || !strings.Contains(sys, "in the language of the question") {
		t.Errorf("system prompt:\n%s", sys)
	}
	if ts := s.Tools(); len(ts) != 1 || !strings.Contains(ts[0].Description, "Search the test index.") {
		t.Errorf("declaration: %+v", ts)
	}
	ans, err := s.Run(context.Background(), "富士山の高さは?", Events{})
	if err != nil || ans != "3,776 m です。" {
		t.Fatalf("%q, %v", ans, err)
	}
	if !slices.Equal(fs.queries, []string{"富士山 高さ", "x"}) {
		t.Errorf("queries %q", fs.queries)
	}
	msgs := s.Messages()
	if got := msgs[3].Text; msgs[3].Role != "tool" || got != "1. 富士山 - Wikipedia\nhttps://ja.wikipedia.org/wiki/富士山\n富士山は日本の活火山。標高は3776.12 m。" {
		t.Errorf("results: %q", got)
	}
	if got := msgs[5].Text; !strings.HasPrefix(got, `No results for "x".`) {
		t.Errorf("no results: %q", got)
	}
	if got := msgs[7].Text; !strings.Contains(got, `has no "query"`) {
		t.Errorf("no query: %q", got)
	}
	fs.err = errors.New("boom")
	if got := s.cfg.search(context.Background(), map[string]any{"query": "y"}).Text; got != "The search failed: boom" {
		t.Errorf("failure: %q", got)
	}
}

// SearchFirst: a first round that is not a search is dropped, and a search for the task's
// first line takes its place; a first round that is one runs as it is. The task's searches
// are limited: past Config.Searches a search returns a hint and the model is asked to answer.
func TestSearchFirst(t *testing.T) {
	fs := &fakeSearch{results: fuji}
	m := &script{answers: []text.Answer{
		said("3,776 m, as I recall."),                              // dropped
		calls(call("search", map[string]any{"query": "富士山の高さは?"})), // the same call: not run
		said("3,776 m です。"),
		calls(call("search", map[string]any{"query": "信濃川"})), // a search: runs as it is
		said("信濃川です。"),
	}}
	s, err := New(m, Config{Dir: t.TempDir(), Tools: []string{"search"}, Search: fs, SearchFirst: true})
	if err != nil {
		t.Fatal(err)
	}
	ans, err := s.Run(context.Background(), "富士山の高さは?\n(標高で)", Events{})
	if err != nil || ans != "3,776 m です。" {
		t.Fatalf("%q, %v", ans, err)
	}
	if !slices.Equal(fs.queries, []string{"富士山の高さは?"}) {
		t.Errorf("queries %q", fs.queries)
	}
	msgs := s.Messages()
	if len(msgs) != 7 || msgs[2].Role != "assistant" || msgs[2].Text != "" || len(msgs[2].ToolCalls) != 1 || msgs[2].ToolCalls[0].Arguments != `{"query":"富士山の高さは?"}` ||
		msgs[3].Role != "tool" || msgs[3].ToolCallID != msgs[2].ToolCalls[0].ID || !strings.HasPrefix(msgs[3].Text, "1. 富士山 - Wikipedia") ||
		msgs[5].Text != nudge || msgs[6].Text != "3,776 m です。" {
		for i, m := range msgs {
			t.Logf("%d %s %q %v", i, m.Role, m.Text, m.ToolCalls)
		}
		t.Fatal("the conversation")
	}
	if len(m.seen) != 3 || len(m.seen[1]) != 4 || m.tools[1] != 1 {
		t.Errorf("%d requests; the second saw %d messages, %d tools", len(m.seen), len(m.seen[1]), m.tools[1])
	}
	if ans, err := s.Run(context.Background(), "日本一長い川は?", Events{}); err != nil || ans != "信濃川です。" {
		t.Fatalf("%q, %v", ans, err)
	}
	if !slices.Equal(fs.queries, []string{"富士山の高さは?", "信濃川"}) || len(s.Messages()) != 11 {
		t.Errorf("queries %q, %d messages", fs.queries, len(s.Messages()))
	}
	// without search among the tools nothing is searched
	m = &script{answers: []text.Answer{said("done")}}
	s, _ = New(m, Config{Dir: t.TempDir(), Tools: []string{"read"}, Search: fs, SearchFirst: true})
	if _, err := s.Run(context.Background(), "x", Events{}); err != nil || len(fs.queries) != 2 || len(m.seen) != 1 {
		t.Errorf("searched without the tool: %q, %v", fs.queries, err)
	}
	// the limit
	fs = &fakeSearch{results: fuji}
	m = &script{answers: []text.Answer{
		calls(call("search", map[string]any{"query": "a"})),
		calls(call("search", map[string]any{"query": "b"})),
		calls(call("search", map[string]any{"query": "c"})),
		said("I could not find it."),
	}}
	s, _ = New(m, Config{Dir: t.TempDir(), Tools: []string{"search"}, Search: fs, Searches: 2})
	ans, err = s.Run(context.Background(), "x", Events{})
	if err != nil || ans != "I could not find it." || !slices.Equal(fs.queries, []string{"a", "b"}) {
		t.Fatalf("%q, %v, queries %q", ans, err, fs.queries)
	}
	msgs = s.Messages()
	if n := len(msgs); msgs[n-3].Text != searchesUp || msgs[n-2].Text != closingSearch || m.tools[3] != 0 {
		t.Errorf("the end of the conversation: %q, %q, %d tools", msgs[n-3].Text, msgs[n-2].Text, m.tools[3])
	}
	if r := []rune(firstLine(strings.Repeat("あ", 120) + "\nx")); len(r) != 100 {
		t.Errorf("firstLine: %d runes", len(r))
	}
}

// The events say each call's ID and file, whether it failed and what it changed.
func TestOutcomes(t *testing.T) {
	skipShell(t)
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "a.txt"), []byte("one\n"), 0o644)
	m := &script{answers: []text.Answer{
		calls(call("read", map[string]any{"path": "none"})),
		calls(call("read", map[string]any{"path": "a.txt"})),
		calls(call("edit", map[string]any{"path": "a.txt", "old": "one", "new": "two"})),
		calls(call("write", map[string]any{"path": "b.txt", "content": "new\n"})),
		calls(call("bash", map[string]any{"command": "exit 3"})),
		calls(call("bash", map[string]any{"command": "touch c"})),
		said("ok"),
	}}
	type got struct {
		c Call
		o Outcome
	}
	var log []got
	s, err := New(m, Config{Dir: dir, Allow: func(_ context.Context, c Call) bool { return c.What != "touch c" }})
	if err != nil {
		t.Fatal(err)
	}
	ev := Events{Result: func(c Call, o Outcome) { log = append(log, got{c, o}) }}
	if _, err := s.Run(context.Background(), "task", ev); err != nil {
		t.Fatal(err)
	}
	if len(log) != 6 {
		t.Fatalf("%d results", len(log))
	}
	for i, want := range []struct {
		id, path string
		failed   bool
	}{
		{"call_1", filepath.Join(dir, "none"), true},
		{"call_2", filepath.Join(dir, "a.txt"), false},
		{"call_3", filepath.Join(dir, "a.txt"), false},
		{"call_4", filepath.Join(dir, "b.txt"), false},
		{"call_5", "", true},
		{"call_6", "", true},
	} {
		if g := log[i]; g.c.ID != want.id || g.c.Path != want.path || g.o.Failed != want.failed {
			t.Errorf("result %d: %s %q failed %v, want %s %q %v (%q)", i, g.c.ID, g.c.Path, g.o.Failed, want.id, want.path, want.failed, g.o.Text)
		}
	}
	if c := log[2].o.Change; c == nil || c.Old != "one\n" || c.New != "two\n" || c.Created {
		t.Errorf("edit's change %+v", c)
	}
	if c := log[3].o.Change; c == nil || c.Old != "" || c.New != "new\n" || !c.Created {
		t.Errorf("write's change %+v", c)
	}
	if log[0].o.Change != nil || log[4].o.Change != nil {
		t.Error("a change for a call that changed nothing")
	}
}

// Extra tools are offered after the others, and asked about when they write.
func TestExtra(t *testing.T) {
	ran := 0
	extra := &Tool{Name: "lookup", Writes: true, Decl: text.Tool{Name: "lookup", Parameters: json.RawMessage(`{"type":"object"}`)},
		Run: func(context.Context, map[string]any) Outcome { ran++; return done("found") }}
	m := &script{answers: []text.Answer{calls(call("lookup", map[string]any{})), said("ok")}}
	asked := 0
	s, err := New(m, Config{Dir: t.TempDir(), Tools: []string{"read"}, Extra: []*Tool{extra},
		Allow: func(context.Context, Call) bool { asked++; return true }})
	if err != nil {
		t.Fatal(err)
	}
	if names := s.Tools(); len(names) != 2 || names[1].Name != "lookup" {
		t.Fatalf("tools %+v", names)
	}
	if _, err := s.Run(context.Background(), "task", Events{}); err != nil {
		t.Fatal(err)
	}
	if ran != 1 || asked != 1 || m.seen[1][3].Text != "found" {
		t.Errorf("ran %d, asked %d, told %q", ran, asked, m.seen[1][3].Text)
	}
	if _, err := New(m, Config{Dir: t.TempDir(), Tools: []string{"read"}, Extra: []*Tool{{Name: "read"}}}); err == nil {
		t.Error("a tool of the same name as read")
	}
}

// memFiles are files in memory, as an editor's buffers: what read sees, where write goes.
type memFiles map[string]string

func (m memFiles) ReadFile(_ context.Context, path string) ([]byte, error) {
	if t, ok := m[path]; ok {
		return []byte(t), nil
	}
	return os.ReadFile(path)
}

func (m memFiles) WriteFile(_ context.Context, path string, data []byte, _ os.FileMode) error {
	m[path] = string(data)
	return nil
}

// read, edit and write go through Config.Files: an unsaved buffer is read, a change goes to it.
func TestFiles(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.txt")
	os.WriteFile(path, []byte("on disk\n"), 0o644)
	files := memFiles{path: "in the buffer\n"}
	m := &script{answers: []text.Answer{
		calls(call("read", map[string]any{"path": "a.txt"})),
		calls(call("edit", map[string]any{"path": "a.txt", "old": "buffer", "new": "editor"})),
		said("ok"),
	}}
	s, err := New(m, Config{Dir: dir, Files: files})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Run(context.Background(), "task", Events{}); err != nil {
		t.Fatal(err)
	}
	if got := m.seen[1][3].Text; got != "in the buffer" {
		t.Errorf("read %q", got)
	}
	if files[path] != "in the editor\n" {
		t.Errorf("buffer %q", files[path])
	}
	if b, _ := os.ReadFile(path); string(b) != "on disk\n" {
		t.Errorf("the disk was written: %q", b)
	}
}

// Restore puts a conversation back, and the call IDs go on from its count.
func TestRestore(t *testing.T) {
	dir := t.TempDir()
	m := &script{answers: []text.Answer{calls(call("read", map[string]any{"path": "none"})), said("ok")}}
	s, _ := New(m, Config{Dir: dir})
	s.Restore([]text.Message{{Role: "system", Text: "old"}, {Role: "user", Text: "hi"}, {Role: "assistant", Text: "hello"}}, 7)
	if msgs := s.Messages(); len(msgs) != 3 || msgs[0].Text == "old" || msgs[1].Text != "hi" {
		t.Fatalf("messages %+v", msgs)
	}
	var id string
	if _, err := s.Run(context.Background(), "again", Events{Call: func(c Call) { id = c.ID }}); err != nil {
		t.Fatal(err)
	}
	if id != "call_8" || s.Calls() != 8 {
		t.Errorf("call %s, %d calls", id, s.Calls())
	}
	if len(m.seen[0]) != 4 || m.seen[0][2].Text != "hello" {
		t.Errorf("the model saw %+v", m.seen[0])
	}
}

// A call whose arguments are not a JSON object is answered with why, and the conversation keeps
// {} for it, so that the next prompt renders (gpt-oss-20b wrote a newline inside a string).
func TestBrokenArguments(t *testing.T) {
	m := &script{answers: []text.Answer{
		{ToolCalls: []text.ToolCall{{ID: "1", Name: "read", Arguments: "{\"path\":\"a\nb\"}"}}},
		said("ok"),
	}}
	s, err := New(m, Config{Dir: t.TempDir(), Tools: []string{"read"}})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), "task", Events{}); err != nil || got != "ok" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	msgs := m.seen[1]
	var kept string
	for _, msg := range msgs {
		if msg.Role == "assistant" && len(msg.ToolCalls) > 0 {
			kept = msg.ToolCalls[0].Arguments
		}
	}
	if kept != "{}" || !strings.Contains(lastTool(msgs), "not a JSON object") {
		t.Errorf("kept %q, result %q", kept, lastTool(msgs))
	}
}

// lossy fails its first requests with text.ErrState, then answers from its script.
type lossy struct {
	script
	fails int
}

func (m *lossy) Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	if m.fails > 0 {
		m.fails--
		return text.Answer{}, fmt.Errorf("remote: %w at position 9", text.ErrState)
	}
	return m.script.Reply(ctx, msgs, o, fn)
}

// A request the model fails with ErrState (it lost its state and started over) is asked again,
// twice at most in a task.
func TestLostState(t *testing.T) {
	m := &lossy{script: script{answers: []text.Answer{said("ok")}}, fails: 2}
	s, err := New(m, Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), "task", Events{}); err != nil || got != "ok" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	m = &lossy{script: script{answers: []text.Answer{said("ok")}}, fails: 3}
	s, _ = New(m, Config{Dir: t.TempDir()})
	if _, err := s.Run(context.Background(), "task", Events{}); !errors.Is(err, text.ErrState) {
		t.Errorf("a third loss: %v, want ErrState", err)
	}
}

// The room kept for the answer is at most half the context: a conversation of 3000 tokens fits a
// context of 8192 with a Reserve of 6144.
func TestReserveHalf(t *testing.T) {
	m := &script{answers: []text.Answer{said("ok")}, context: 8192}
	s, err := New(m, Config{Dir: t.TempDir(), Reserve: 6144})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), strings.Repeat("word ", 2400), Events{}); err != nil || got != "ok" {
		t.Errorf("Run = %q, %v", got, err)
	}
}
