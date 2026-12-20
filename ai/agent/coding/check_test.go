package coding

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// checkDir is a directory with f.txt, which the check wants to say good.
func checkDir(t *testing.T) string {
	t.Helper()
	skipShell(t)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "f.txt"), []byte("bad\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func editF(old, new string) text.Answer {
	return calls(call("edit", map[string]any{"path": "f.txt", "old": old, "new": new}))
}

// lastTool is the last tool message of a request.
func lastTool(msgs []text.Message) string {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == "tool" {
			return msgs[i].Text
		}
	}
	return ""
}

// Config.Check runs after a round that changed a file, not after one that only read; an answer
// while it fails is sent back once, and the answer after it fixed the file ends the task.
func TestCheck(t *testing.T) {
	dir := checkDir(t)
	const check = "grep -q good f.txt"
	m := &script{answers: []text.Answer{
		calls(call("read", map[string]any{"path": "f.txt"})),
		editF("bad", "worse"),
		said("done"),
		editF("worse", "good"),
		said("fixed"),
	}}
	s, err := New(m, Config{Dir: dir, Check: check})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(s.System(), "the check ("+check+") runs") {
		t.Errorf("the prompt lacks the check:\n%s", s.System())
	}
	var ran []string
	ev := Events{Result: func(c Call, o Outcome) {
		if c.Name == "check" {
			ran = append(ran, fmt.Sprintf("%s failed=%v", c.What, o.Failed))
		}
	}}
	got, err := s.Run(context.Background(), "make f.txt good", ev)
	if err != nil || got != "fixed" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	if want := []string{check + " failed=true", check + " failed=false"}; strings.Join(ran, ";") != strings.Join(want, ";") {
		t.Errorf("checks run: %q, want %q", ran, want)
	}
	if r := lastTool(m.seen[1]); strings.Contains(r, "check") {
		t.Errorf("the check ran after a read: %q", r)
	}
	if r := lastTool(m.seen[2]); !strings.HasPrefix(r, "Edited f.txt at line 1.\n\nThe check ("+check+") fails:\n") {
		t.Errorf("after the first edit: %q", r)
	}
	back := m.seen[3][len(m.seen[3])-1]
	if back.Role != "user" || back.Text != fmt.Sprintf(stillFails, check) {
		t.Errorf("the answer was not sent back: %+v", back)
	}
	if r := lastTool(m.seen[4]); !strings.Contains(r, "The check ("+check+") passes.") {
		t.Errorf("after the fix: %q", r)
	}

	// sent back once: the second answer while it fails ends the task, with ErrCheck
	if err := os.WriteFile(filepath.Join(dir, "f.txt"), []byte("bad\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	m = &script{answers: []text.Answer{
		calls(call("read", map[string]any{"path": "f.txt"})),
		editF("bad", "worse"),
		said("done"),
		said("the check wants good, the task says worse"),
	}}
	if s, err = New(m, Config{Dir: dir, Check: check}); err != nil {
		t.Fatal(err)
	}
	if got, err := s.Run(context.Background(), "make f.txt worse", Events{}); !errors.Is(err, ErrCheck) || got != "the check wants good, the task says worse" {
		t.Errorf("Run = %q, %v", got, err)
	}
}

// The tool check registers the model's command for the task: it runs at once, and after each
// round that changes a file until the task ends; a command the guards refuse is not registered.
func TestCheckTool(t *testing.T) {
	dir := checkDir(t)
	m := &script{answers: []text.Answer{
		calls(call("check", map[string]any{"command": "rm -rf /bonsaiai-no-such-dir"})),
		calls(call("check", map[string]any{"command": "grep -q good f.txt"})),
		calls(call("read", map[string]any{"path": "f.txt"})),
		editF("bad", "good"),
		said("fixed"),
		// the next task has no check
		editF("good", "bad"),
		said("undone"),
	}}
	s, err := New(m, Config{Dir: dir, Tools: []string{"read", "edit", "check"}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(s.System(), "register with check") {
		t.Errorf("the prompt lacks the rule of check:\n%s", s.System())
	}
	if got, err := s.Run(context.Background(), "make f.txt good", Events{}); err != nil || got != "fixed" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	if r := lastTool(m.seen[1]); strings.Contains(r, "registered") {
		t.Errorf("a refused command was registered: %q", r)
	}
	if r := lastTool(m.seen[2]); !strings.HasPrefix(r, "The check is registered. It fails now:\n") {
		t.Errorf("registered: %q", r)
	}
	if r := lastTool(m.seen[4]); !strings.Contains(r, "The check (grep -q good f.txt) passes.") {
		t.Errorf("after the edit: %q", r)
	}
	if got, err := s.Run(context.Background(), "make it bad again", Events{}); err != nil || got != "undone" {
		t.Fatalf("second task: Run = %q, %v", got, err)
	}
	if r := lastTool(m.seen[6]); r != "Edited f.txt at line 1." {
		t.Errorf("the check of the task before ran: %q", r)
	}
}

// A check found for the directory is asked for before its first run alone, and one that is not
// allowed is not run again in the session, in later tasks either.
func TestCheckFound(t *testing.T) {
	const check = "grep -q good f.txt"
	for _, allow := range []bool{true, false} {
		dir := checkDir(t)
		m := &script{answers: []text.Answer{
			calls(call("read", map[string]any{"path": "f.txt"})),
			editF("bad", "worse"),
			editF("worse", "good"),
			said("fixed"),
			editF("good", "bad"),
			said("undone"),
			said("it is bad now"),
		}}
		var asked []string
		s, err := New(m, Config{Dir: dir, Check: check, CheckFound: true, Allow: func(_ context.Context, c Call) bool {
			if c.Name != "check" {
				return true
			}
			asked = append(asked, c.What)
			return allow
		}})
		if err != nil {
			t.Fatal(err)
		}
		ran := 0
		ev := Events{Result: func(c Call, o Outcome) {
			if c.Name == "check" && o.Text != "Not allowed by the user." {
				ran++
			}
		}}
		got, err := s.Run(context.Background(), "make f.txt good", ev)
		if err != nil || got != "fixed" {
			t.Fatalf("allow %v: Run = %q, %v", allow, got, err)
		}
		if len(asked) != 1 || asked[0] != check {
			t.Errorf("allow %v: asked %q, want once", allow, asked)
		}
		first := lastTool(m.seen[2])
		if allow {
			if ran != 2 || !strings.Contains(first, "The check ("+check+") fails:") {
				t.Errorf("allowed: ran %d times, first %q", ran, first)
			}
			// the next task ends while it fails: the check of the session still runs
			if _, err := s.Run(context.Background(), "make it bad again", ev); !errors.Is(err, ErrCheck) {
				t.Errorf("allowed: the second task: %v, want ErrCheck", err)
			}
			continue
		}
		if ran != 0 || !strings.Contains(first, "is not allowed by the user and does not run") {
			t.Errorf("not allowed: ran %d times, first %q", ran, first)
		}
		if r := lastTool(m.seen[3]); r != "Edited f.txt at line 1." {
			t.Errorf("not allowed: after the second edit: %q", r)
		}
		if got, err := s.Run(context.Background(), "make it bad again", ev); err != nil || got != "undone" {
			t.Errorf("not allowed: the second task: %q, %v", got, err)
		}
		if len(asked) != 1 || ran != 0 {
			t.Errorf("not allowed: asked %d times, ran %d times in the end", len(asked), ran)
		}
	}
}

// A found check that does not finish in time is not run again; one given (Config.Check alone)
// goes on failing.
func TestCheckFoundSlow(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("sleep")
	}
	const check = "sleep 5"
	for _, found := range []bool{true, false} {
		m := &script{answers: []text.Answer{
			calls(call("read", map[string]any{"path": "f.txt"})),
			editF("bad", "worse"),
			editF("worse", "good"),
			said("done"),
			said("done"),
		}}
		s, err := New(m, Config{Dir: checkDir(t), Check: check, CheckFound: found, Timeout: 200 * time.Millisecond})
		if err != nil {
			t.Fatal(err)
		}
		ran := 0
		ev := Events{Result: func(c Call, o Outcome) {
			if c.Name == "check" {
				ran++
			}
		}}
		_, err = s.Run(context.Background(), "make f.txt good", ev)
		if found {
			if err != nil || ran != 1 || !strings.Contains(lastTool(m.seen[2]), "did not finish in 0 seconds and does not run again") {
				t.Errorf("found: %v, ran %d times, %q", err, ran, lastTool(m.seen[2]))
			}
		} else if !errors.Is(err, ErrCheck) || ran != 2 {
			t.Errorf("given: %v, ran %d times", err, ran)
		}
	}
}

// DetectCheck names the command of the first kind of project it knows in the directory.
func TestDetectCheck(t *testing.T) {
	on := func(program string) bool {
		_, err := exec.LookPath(program)
		return err == nil
	}
	python := "python3"
	if !on(python) {
		python = ""
	}
	tests := []struct {
		name          string
		files         map[string]string
		program, want string
		from          string
	}{
		{name: "nothing", files: map[string]string{"main.c": "int main(){}"}},
		{name: "go", files: map[string]string{"go.mod": "module x\n", "Makefile": "test:\n\tgo test\n"}, program: "go", want: "go test ./...", from: "go.mod"},
		{name: "cargo", files: map[string]string{"Cargo.toml": "[package]\n"}, program: "cargo", want: "cargo test", from: "Cargo.toml"},
		{name: "npm", files: map[string]string{"package.json": `{"scripts": {"test": "vitest run"}}`}, program: "npm", want: "npm test", from: "package.json"},
		{name: "npm init", files: map[string]string{"package.json": `{"scripts": {"test": "echo \"Error: no test specified\" && exit 1"}}`}},
		{name: "npm no script", files: map[string]string{"package.json": `{"name": "x"}`}},
		{name: "unittest", files: map[string]string{"leap_test.py": "import unittest\n"}, program: python, want: python + ` -m unittest discover -p "*_test.py"`, from: "leap_test.py"},
		{name: "unittest tests", files: map[string]string{"tests/test_leap.py": "import unittest\n"}, program: python, want: python + " -m unittest discover -s tests", from: "tests/test_leap.py"},
		{name: "pytest", files: map[string]string{"test_a.py": "import unittest\n", "test_b.py": "def test_b():\n    assert True\n"}, program: python, want: python + " -m pytest -q", from: "test_a.py"},
		{name: "make", files: map[string]string{"Makefile": "all: x\n\ntest: all\n\t./x\n"}, program: "make", want: "make test", from: "Makefile"},
		{name: "make variable", files: map[string]string{"Makefile": "test := 1\nall:\n\ttrue\n"}},
	}
	for _, tt := range tests {
		if tt.want != "" && (tt.program == "" || !on(tt.program)) {
			continue // not on this machine
		}
		dir := t.TempDir()
		for name, content := range tt.files {
			p := filepath.Join(dir, filepath.FromSlash(name))
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if got, from := DetectCheck(dir); got != tt.want || from != tt.from {
			t.Errorf("%s: %q from %q, want %q from %q", tt.name, got, from, tt.want, tt.from)
		}
	}
}

// A task that ends without a change, while the check fails, runs the check once and is sent back
// (a model that says the work is done without touching the code); a passing check ends it.
func TestCheckAtEnd(t *testing.T) {
	dir := checkDir(t)
	const check = "grep -q good f.txt"
	m := &script{answers: []text.Answer{
		said("done"),
		calls(call("read", map[string]any{"path": "f.txt"})),
		editF("bad", "good"),
		said("fixed"),
	}}
	s, err := New(m, Config{Dir: dir, Check: check})
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Run(context.Background(), "make f.txt good", Events{})
	if err != nil || got != "fixed" {
		t.Fatalf("Run = %q, %v", got, err)
	}
	if len(m.seen) != 4 || !strings.Contains(m.seen[1][len(m.seen[1])-1].Text, "still fails") {
		t.Errorf("the answer was not sent back with the check: %d requests", len(m.seen))
	}

	// the check passes: the answer ends the task at once
	dir = checkDir(t)
	if err := os.WriteFile(filepath.Join(dir, "f.txt"), []byte("good\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	m = &script{answers: []text.Answer{said("nothing to do")}}
	s, _ = New(m, Config{Dir: dir, Check: check})
	if got, err := s.Run(context.Background(), "make f.txt good", Events{}); err != nil || got != "nothing to do" || len(m.seen) != 1 {
		t.Errorf("Run = %q, %v after %d requests", got, err, len(m.seen))
	}
}

// A found check that ran to its end once and then does not finish is the change's (a loop that
// never ends): it stays, failing, not dropped as too slow.
func TestCheckFoundHangsAfterRunning(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("sleep")
	}
	// fast while f.txt is not "worse", endless after
	const check = `grep -q worse f.txt && sleep 5; exit 1`
	m := &script{answers: []text.Answer{
		calls(call("read", map[string]any{"path": "f.txt"})),
		editF("bad", "good"),
		editF("good", "worse"),
		said("done"),
		said("done"),
	}}
	s, err := New(m, Config{Dir: checkDir(t), Check: check, CheckFound: true, Timeout: 300 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	ran := 0
	ev := Events{Result: func(c Call, o Outcome) {
		if c.Name == "check" {
			ran++
		}
	}}
	_, err = s.Run(context.Background(), "make f.txt good", ev)
	if ran < 2 || strings.Contains(lastTool(m.seen[3]), "does not run again") || !strings.Contains(lastTool(m.seen[3]), "never end") {
		t.Errorf("%v, ran %d times, %q", err, ran, lastTool(m.seen[3]))
	}
}
