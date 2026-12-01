package coding

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/agent/memory"
	"github.com/shibukawa/bonsaiai/ai/text"
)

func TestMemorySession(t *testing.T) {
	ctx := context.Background()
	m, err := memory.OpenFile(filepath.Join(t.TempDir(), "m"))
	if err != nil {
		t.Fatal(err)
	}
	m.Add(ctx, "Tests run with make check.")
	for i := range 20 {
		m.Add(ctx, strings.Repeat("filler ", 10)+string(rune('a'+i)))
	}
	m.Add(ctx, "The staging server is staging.example.com.")
	model := &script{answers: []text.Answer{
		{ToolCalls: []text.ToolCall{{ID: "1", Name: "remember", Arguments: `{"note": "Use Go 1.26."}`}}},
		{Text: "Kept."},
		{Text: "make check"},
	}}
	s, err := New(model, Config{Dir: t.TempDir(), Tools: []string{"read"}, Memory: m, CoreChars: 200})
	if err != nil {
		t.Fatal(err)
	}
	system := s.System()
	if !strings.Contains(system, "staging.example.com") || strings.Contains(system, "make check") {
		t.Errorf("the system prompt has the newest notes only:\n%s", system)
	}
	if _, err := s.Run(context.Background(), "Remember to use Go 1.26.", Events{}); err != nil {
		t.Fatal(err)
	}
	if s.System() != system {
		t.Error("the system prompt changed within the conversation")
	}
	if !strings.Contains(model.seen[1][len(model.seen[1])-1].Text, "Kept as note [23]") {
		t.Errorf("remember: %q", model.seen[1][len(model.seen[1])-1].Text)
	}
	if _, err := s.Run(context.Background(), "How do I run the tests?", Events{}); err != nil {
		t.Fatal(err)
	}
	task := model.seen[2][len(model.seen[2])-1].Text
	if !strings.Contains(task, "[1] Tests run with make check.") {
		t.Errorf("the note was not found for the task:\n%s", task)
	}
	s.cfg.Found = -1
	if r := s.request(ctx, "How do I run the tests?"); r != "How do I run the tests?" {
		t.Errorf("Found -1 found notes: %q", r)
	}
	s.Reset()
	if !strings.Contains(s.System(), "Use Go 1.26.") {
		t.Errorf("the new note is not in the next conversation's prompt:\n%s", s.System())
	}
	if r := s.request(ctx, "Remember: deploy with make deploy."); !strings.HasSuffix(r, memory.Hint) {
		t.Errorf("no hint: %q", r)
	}

	other, _ := memory.OpenFile(filepath.Join(t.TempDir(), "other"))
	other.Add(ctx, "Another project's note.")
	if err := s.SetMemory(other); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(s.System(), "Another project's note.") || strings.Contains(s.System(), "Use Go 1.26.") || len(s.Core()) != 1 {
		t.Errorf("after SetMemory:\n%s", s.System())
	}
	plain, _ := New(model, Config{Dir: t.TempDir(), Tools: []string{"read"}})
	if err := plain.SetMemory(other); err == nil {
		t.Error("SetMemory on a session without one")
	}
	for _, d := range plain.Tools() {
		if d.Name == "remember" {
			t.Error("remember offered without a memory")
		}
	}
}

func TestFoldMatches(t *testing.T) {
	s := &Session{cfg: Config{FoldMatches: 3}, task: "Run s1.sh and tell me the release code it printed."}
	lines := []string{"step 1: worker 7 finished"}
	for i := range 60 {
		lines = append(lines, fmt.Sprintf("step %d: worker finished its batch", i+2))
	}
	lines[40] = "release code: 3fa2c1d0"
	got := s.fold(strings.Join(lines, "\n"))
	want := "step 1: worker 7 finished\n[... 60 more lines omitted]\nline 41: release code: 3fa2c1d0"
	if got != want {
		t.Errorf("fold:\n%s\nwant:\n%s", got, want)
	}
}
