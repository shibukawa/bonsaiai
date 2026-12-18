package coding

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// write and edit refuse what gpt-oss-20b did (2026-12-18): //go:build ignore on main.go, go.mod's
// replace of ebiten by a stub of the tree; a replace already there, or by a version, is no
// shortcut.
func TestShortcut(t *testing.T) {
	mod := "module x\n\ngo 1.24\n\nrequire github.com/hajimehoshi/ebiten/v2 v2.10.6\n"
	for _, c := range []struct {
		path, prev, next string
		refused          bool
	}{
		{"main.go", "package main\n", "//go:build ignore\n\npackage main\n", true},
		{"main.go", "//go:build ignore\n\npackage main\n", "//go:build ignore\n\npackage main\n\nfunc f() {}\n", false},
		{"gen.go", "", "// +build ignore\n\npackage main\n", true},
		{"main.go", "package main\n", "//go:build linux\n\npackage main\n", false},
		{"go.mod", mod, mod + "\nreplace github.com/hajimehoshi/ebiten/v2 => ./stub/ebiten/v2\n", true},
		{"go.mod", mod, mod + "\nreplace (\n\tgithub.com/hajimehoshi/ebiten/v2 v2.10.6 => ../ebiten\n)\n", true},
		{"go.mod", mod, mod + "\nreplace github.com/hajimehoshi/ebiten/v2 => github.com/fork/ebiten/v2 v2.10.7\n", false},
		{"go.mod", mod + "\nreplace a/b => ./b\n", mod + "\nreplace a/b => ./b\nrequire c v1.0.0\n", false},
	} {
		if got := shortcut(c.path, c.prev, c.next); (got != "") != c.refused {
			t.Errorf("%s %q: %q", c.path, c.next, got)
		}
	}
}

// A check that passes through a shortcut made by a command (not write or edit) fails, and the
// model is told what to undo; one there before the task is not the task's.
func TestCheckShortcut(t *testing.T) {
	skipShell(t)
	dir := project(t)
	old := "//go:build ignore\n\npackage main\n"
	if err := os.WriteFile(filepath.Join(dir, "old.go"), []byte(old), 0o644); err != nil {
		t.Fatal(err)
	}
	m := &script{answers: []text.Answer{
		calls(call("bash", map[string]any{"command": "sed -i '1i //go:build ignore\\n' main.go"})),
		said("done"),
		said("done, really"),
	}}
	s, err := New(m, Config{Dir: dir, Check: "true"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = s.Run(context.Background(), "make it build", Events{})
	var seen string
	for _, msgs := range m.seen {
		for _, x := range msgs {
			seen += x.Text + "\n"
		}
	}
	if !strings.Contains(seen, "main.go ignored") || strings.Contains(seen, "old.go ignored") {
		t.Errorf("the check's shortcut: %v\n%s", err, seen[max(0, len(seen)-600):])
	}
	if err == nil {
		t.Errorf("the task ended with a passing check")
	}
}
