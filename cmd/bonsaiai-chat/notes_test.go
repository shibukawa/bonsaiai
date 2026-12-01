package main

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/agent/coding"
	"github.com/shibukawa/bonsaiai/ai/agent/memory"
	"github.com/shibukawa/bonsaiai/ai/text"
)

// silent is a model that is never asked.
type silent struct{}

func (silent) Reply(context.Context, []text.Message, text.ChatOptions, func(text.Delta) bool) (text.Answer, error) {
	return text.Answer{Text: "ok", Finish: "stop"}, nil
}
func (silent) Count(context.Context, []text.Message, text.ChatOptions) (int, error) { return 1, nil }
func (silent) Context() int                                                         { return 1 << 16 }

func TestNotesSessions(t *testing.T) {
	ctx := context.Background()
	dir := memory.Dir(filepath.Join(t.TempDir(), "memory"))
	work := filepath.Join(t.TempDir(), "myproj")

	ns, store, err := openNotes(ctx, dir, work, "")
	if err != nil || ns.name != "myproj" {
		t.Fatalf("default set %q, %v", ns.name, err)
	}
	s, err := coding.New(silent{}, coding.Config{Dir: t.TempDir(), Tools: []string{"read"}, Memory: store})
	if err != nil {
		t.Fatal(err)
	}
	cs := ns.commands(s)
	cs.do("/memory add Tests run with make check.")
	if all, _ := store.Notes(ctx); len(all) != 1 || all[0].Text != "Tests run with make check." {
		t.Fatalf("/memory add: %v", all)
	}

	cs.do("/session other")
	if ns.name != "other" || strings.Contains(s.System(), "make check") {
		t.Fatalf("/session other: %q\n%s", ns.name, s.System())
	}
	cs.do("/memory add Another note.")
	again, _, _ := openNotes(ctx, dir, work, "")
	if again.name != "other" {
		t.Errorf("the set chosen for the directory is %q, want other", again.name)
	}
	if names, _ := dir.Names(ctx); strings.Join(names, ",") != "myproj,other" {
		t.Errorf("sets %v", names)
	}

	cs.do("/session myproj") // back to the directory's own: nothing chosen
	if !strings.Contains(s.System(), "[1] Tests run with make check.") {
		t.Errorf("back to myproj:\n%s", s.System())
	}
	if len(again.chosen()) != 0 {
		t.Errorf("chosen %v", again.chosen())
	}
	cs.do("/memory forget 1")
	if all, _ := s.Memory().Notes(ctx); len(all) != 0 {
		t.Errorf("/memory forget: %v", all)
	}
	cs.do("/session ../x") // refused
	if ns.name != "myproj" {
		t.Errorf("a bad name switched to %q", ns.name)
	}
}
