package coding

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// node --test's and go test's results are read by test.
func TestTestResults(t *testing.T) {
	node := "✔ parse (2.1ms)\n✖ format (0.5ms)\n✔ test/agari.test.js (47.7ms)\n  ✖ inner case (1ms)\n"
	p, f := testResults(node)
	if !p["parse"] || !p["test/agari.test.js"] || !f["format"] || !f["inner case"] || p["format"] {
		t.Errorf("node: %v %v", p, f)
	}
	goOut := "--- FAIL: TestParse (0.00s)\nFAIL\tx/tiles\t0.01s\nok  \tx/agari\t0.02s\n--- PASS: TestWaits (0.00s)\n"
	p, f = testResults(goOut)
	if !f["TestParse"] || !f["x/tiles"] || !p["x/agari"] || !p["TestWaits"] {
		t.Errorf("go: %v %v", p, f)
	}
}

// A failing check names the tests that passed when the task began.
func TestBroken(t *testing.T) {
	s := &Session{passedAtStart: map[string]bool{"format": true, "parse": true}}
	got := s.broken("✔ parse (1ms)\n✖ format (1ms)\n✖ waits (1ms)\n")
	if !strings.Contains(got, "fail now: format.") || strings.Contains(got, "waits") {
		t.Errorf("broken: %q", got)
	}
	if s.broken("✖ waits (1ms)\n") != "" {
		t.Errorf("a new test's failure taken for a break")
	}
}

// The paths a task names that are not there.
func TestNamedMissing(t *testing.T) {
	dir := project(t)
	s := &Session{cfg: Config{Dir: dir}}
	task := "src/agari.js を作って。テストは test/agari.test.js に。main.go と index.html も見て。例: \"123m\"、v1.2 は版"
	got := s.namedMissing(task)
	want := []string{"src/agari.js", "test/agari.test.js", "index.html"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("missing %q, want %q", got, want)
	}
}

// gpt-oss-20b's arguments with a quote or bracket out of place are read by the parameter names.
func TestLenientArgs(t *testing.T) {
	dir := project(t)
	s, err := New(&script{}, Config{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	tool := func(name string) *Tool {
		for _, u := range s.tools {
			if u.Name == name {
				return u
			}
		}
		t.Fatalf("no %s", name)
		return nil
	}
	// a bracket after the string (gpt-oss-20b's T2, 2026-12-19)
	raw := `{"command":"node -e \"import('./src/tiles.js').then(m=>{console.log(m.parse('123m'))})\""],"timeout": 10000}`
	args, ok := lenientArgs(tool("bash"), raw)
	if !ok || args["command"] != `node -e "import('./src/tiles.js').then(m=>{console.log(m.parse('123m'))})"` || args["timeout"] != 10000.0 {
		t.Errorf("bash: %v %#v", ok, args)
	}
	// a quote not escaped inside the content
	raw = `{"path":"a.js","content":"const s = "x";\nexport default s;\n"}`
	args, ok = lenientArgs(tool("write"), raw)
	if !ok || args["path"] != "a.js" || args["content"] != "const s = \"x\";\nexport default s;\n" {
		t.Errorf("write: %v %#v", ok, args)
	}
	if _, ok := lenientArgs(tool("write"), `not json at all`); ok {
		t.Errorf("read prose as arguments")
	}
	// through a call: the file is written
	m := &script{answers: []text.Answer{
		calls(text.ToolCall{ID: "c1", Name: "write", Arguments: `{"path":"b.js","content":"const q = "y";\n"}`}),
		said("done"),
	}}
	s, _ = New(m, Config{Dir: dir})
	if _, err := s.Run(context.Background(), "write it", Events{}); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(filepath.Join(dir, "b.js")); err != nil || string(b) != "const q = \"y\";\n" {
		t.Errorf("b.js: %q %v", b, err)
	}
}

// An answer that ends the task while a file it names is missing is sent back once.
func TestNamedSentBack(t *testing.T) {
	dir := project(t)
	m := &script{answers: []text.Answer{
		said("done"),
		calls(call("write", map[string]any{"path": "notes.md", "content": "x\n"})),
		said("done now"),
	}}
	s, _ := New(m, Config{Dir: dir})
	got, err := s.Run(context.Background(), "write notes.md", Events{})
	if err != nil || got != "done now" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	if last := m.seen[1][len(m.seen[1])-1]; last.Role != "user" || !strings.Contains(last.Text, "notes.md") {
		t.Errorf("sent back: %+v", last)
	}
}
