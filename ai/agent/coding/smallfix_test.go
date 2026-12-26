package coding

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// Files printed with cat, sed -n, head... count as read: edit takes them after.
func TestShownFiles(t *testing.T) {
	skipShell(t)
	dir := project(t)
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := Config{Dir: dir}
	c := &cfg
	got := c.shownFiles("cat main.go && sed -n '1,20p' go.mod | head -3 && ls -la && cat nope.go")
	if len(got) != 2 || filepath.Base(got[0]) != "main.go" || filepath.Base(got[1]) != "go.mod" {
		t.Fatalf("shown: %q", got)
	}
	m := &script{answers: []text.Answer{
		calls(call("bash", map[string]any{"command": "cat main.go"})),
		calls(call("edit", map[string]any{"path": "main.go", "old": "return a - b", "new": "return a + b"})),
		said("done"),
	}}
	s, err := New(m, Config{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	var results []string
	if _, err := s.Run(context.Background(), "fix add", Events{Result: func(c Call, o Outcome) { results = append(results, o.Text) }}); err != nil {
		t.Fatal(err)
	}
	if len(results) != 2 || !strings.HasPrefix(results[1], "Edited main.go") {
		t.Errorf("edit after cat: %q", results)
	}
}

// A package Node cannot find, in a project with no dependencies, is said not to be installed.
func TestModuleHint(t *testing.T) {
	dir := t.TempDir()
	c := &Config{Dir: dir}
	out := "Error: Cannot find module 'esbuild-register'\nRequire stack:"
	if c.moduleHint(out) != "" {
		t.Errorf("a hint without package.json")
	}
	os.WriteFile(filepath.Join(dir, "package.json"), []byte(`{"type": "module", "scripts": {"test": "node --test"}}`), 0o644)
	if h := c.moduleHint(out); !strings.Contains(h, "esbuild-register is not installed") {
		t.Errorf("hint: %q", h)
	}
	if h := c.moduleHint("Cannot find module './src/x.js'"); h != "" {
		t.Errorf("a hint for the project's own file: %q", h)
	}
	os.WriteFile(filepath.Join(dir, "package.json"), []byte(`{"dependencies": {"a": "1"}}`), 0o644)
	if h := c.moduleHint(out); h != "" {
		t.Errorf("a hint with dependencies: %q", h)
	}
}

// A JavaScript file that Node does not parse is said so after its write.
func TestJSSyntax(t *testing.T) {
	if _, err := exec.LookPath("node"); err != nil {
		t.Skip("no node")
	}
	dir := t.TempDir()
	bad, good := filepath.Join(dir, "bad.js"), filepath.Join(dir, "good.mjs")
	os.WriteFile(bad, []byte("const a = 1;\nconst a = 2;\n"), 0o644)
	os.WriteFile(good, []byte("export const a = 1;\n"), 0o644)
	if h := jsSyntax(bad); !strings.Contains(h, "not valid JavaScript") || !strings.Contains(h, "already been declared") {
		t.Errorf("bad: %q", h)
	}
	if h := jsSyntax(good); h != "" {
		t.Errorf("good: %q", h)
	}
	if h := jsSyntax(filepath.Join(dir, "x.go")); h != "" {
		t.Errorf("not js: %q", h)
	}
}

// An answer cut at the limit inside a call is sent back to be written in parts; the task goes
// on to its answer.
func TestCutCall(t *testing.T) {
	dir := project(t)
	cut := text.Answer{Text: "Writing it.", Raw: "Writing it.<tool_call>\n<function=write>\n<parameter=path>\nbig.js\n</parameter>\n<parameter=content>\nconst x", Finish: "length"}
	m := &script{answers: []text.Answer{cut, said("written in parts")}}
	s, err := New(m, Config{Dir: dir, MaxTokens: 2048})
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Run(context.Background(), "write the big file", Events{})
	if err != nil || got != "written in parts" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	last := m.seen[1][len(m.seen[1])-1]
	if last.Role != "user" || !strings.Contains(last.Text, "Write it in parts") {
		t.Errorf("sent back: %+v", last)
	}
	// a call parsed from an answer cut at the limit, its arguments cut (gpt-oss-20b's), is not
	// run with {} but sent back the same way
	parsed := text.Answer{Raw: `<|channel|>commentary to=functions.write<|message|>{"path":"big.go","content":"package main\n`, Finish: "tool_calls",
		Stats:     text.Stats{Generated: 2048},
		ToolCalls: []text.ToolCall{{ID: "call_0", Name: "write", Arguments: `{"path":"big.go","content":"package main\n`}}}
	m = &script{answers: []text.Answer{parsed, said("written in parts")}}
	s, _ = New(m, Config{Dir: dir, MaxTokens: 2048})
	if got, err := s.Run(context.Background(), "write the big file", Events{}); err != nil || got != "written in parts" {
		t.Fatalf("parsed cut: Run = %q, %v", got, err)
	}
	if last := m.seen[1][len(m.seen[1])-1]; last.Role != "user" || !strings.Contains(last.Text, "Write it in parts") {
		t.Errorf("parsed cut, sent back: %+v", last)
	}
	if _, err := os.Stat(filepath.Join(dir, "big.go")); err == nil {
		t.Error("the cut write ran")
	}
	// a cut answer with no call is still ErrCut
	m = &script{answers: []text.Answer{{Text: "a long explanation", Raw: "a long explanation", Finish: "length"}}}
	s, _ = New(m, Config{Dir: dir, MaxTokens: 2048})
	if _, err := s.Run(context.Background(), "explain", Events{}); err != ErrCut {
		t.Errorf("no call: %v", err)
	}
}

func TestAnnounces(t *testing.T) {
	for answer, want := range map[string]bool{
		"We need to implement filtering by assignee and kind in the listItems handler.\n\nOpen internal/api/items.go.": true,
		"Let me start writing the complete service.":                                 true,
		"I'll add the route next.":                                                   true,
		"Now I will create main.go:":                                                 true,
		"I added the blocked field and its check. The tests pass.":                   false,
		"Done: the ranks shift down correctly now.\n\nLet me know if you want more.": false,
		"": false,
	} {
		if got := announces(answer); got != want {
			t.Errorf("announces(%q) = %v, want %v", answer, got, want)
		}
	}
}

// An answer that says its next step and calls nothing is sent back once.
func TestAnnounceSentBack(t *testing.T) {
	dir := project(t)
	m := &script{answers: []text.Answer{said("Open main.go."), said("Open main.go."), said("unreachable")}}
	s, err := New(m, Config{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Run(context.Background(), "fix add", Events{})
	if err != nil || got != "Open main.go." {
		t.Fatalf("Run = %q, %v", got, err)
	}
	if len(m.seen) != 2 || !strings.Contains(m.seen[1][len(m.seen[1])-1].Text, "called no tool") {
		t.Errorf("requests %d; last %+v", len(m.seen), m.seen[len(m.seen)-1][len(m.seen[len(m.seen)-1])-1])
	}
}

// The cuts sent back are counted in a row: a file written between them starts the count again.
func TestCutsInARow(t *testing.T) {
	dir := project(t)
	cut := text.Answer{Text: "Writing it.", Raw: "Writing it.<tool_call>\n<function=write>\n<parameter=path>\nbig.go\n", Finish: "length"}
	part := func(name string) text.Answer {
		return calls(call("write", map[string]any{"path": name, "content": "package main\n"}))
	}
	m := &script{answers: []text.Answer{cut, cut, part("a.go"), cut, cut, part("b.go"), cut, said("done")}}
	s, err := New(m, Config{Dir: dir, MaxTokens: 2048})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), "write the big file", Events{}); err != nil || got != "done" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	// three in a row end the task
	m = &script{answers: []text.Answer{cut, cut, cut}}
	s, _ = New(m, Config{Dir: dir, MaxTokens: 2048})
	if _, err := s.Run(context.Background(), "write the big file", Events{}); err != ErrCut {
		t.Errorf("three in a row: %v", err)
	}
}

// The end of a summary is no next step.
func TestAnnouncesNotSummary(t *testing.T) {
	for _, answer := range []string{
		"I have created `hello.go`.\n\nThen, I ran it using `go run hello.go`, and it successfully printed \"hello\".",
		"The fix is in place. Run `go test ./...` to see it pass.",
	} {
		if announces(answer) {
			t.Errorf("announces(%q)", answer)
		}
	}
}
