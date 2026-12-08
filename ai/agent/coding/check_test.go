package coding

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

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
