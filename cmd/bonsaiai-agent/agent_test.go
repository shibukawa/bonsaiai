package main

import (
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/chatcli"
	"github.com/shibukawa/bonsaiai/internal/console"
)

func TestPreview(t *testing.T) {
	if got := preview("a\nb\n", 5); got != "a\nb" {
		t.Errorf("short: %q", got)
	}
	if got := preview("1\n2\n3\n4\n5\n6\n7\n", 5); got != "1\n2\n3\n4\n5\n… 2 more lines" {
		t.Errorf("long: %q", got)
	}
}

func TestRead(t *testing.T) {
	in := console.NewPlainEditor(strings.NewReader("one \\\n two\n\nlast"), io.Discard)
	if got, ok := chatcli.Read(in); !ok || got != "one \n two" {
		t.Errorf("continued: %q, %v", got, ok)
	}
	if got, ok := chatcli.Read(in); !ok || got != "" {
		t.Errorf("empty: %q, %v", got, ok)
	}
	if got, ok := chatcli.Read(in); !ok || got != "last" {
		t.Errorf("no newline: %q, %v", got, ok)
	}
	if _, ok := chatcli.Read(in); ok {
		t.Error("read past the end")
	}
}

// Without --check the check is the one found for the working directory, unless --no-check or
// the tools change no file; --check and --no-check do not go together.
func TestCheckOf(t *testing.T) {
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("no go on PATH")
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		args          []string
		command, from string
	}{
		{nil, "go test ./...", "go.mod"},
		{[]string{"--check", "make check"}, "make check", ""},
		{[]string{"--no-check"}, "", ""},
		{[]string{"--tools", "search,fetch"}, "", ""},
		{[]string{"--tools", "read,write"}, "go test ./...", "go.mod"},
	}
	for _, tt := range tests {
		c, _ := parse(t, append([]string{"run"}, tt.args...)...)
		if command, from := c.Task.checkOf(dir); command != tt.command || from != tt.from {
			t.Errorf("%v: %q found by %q, want %q by %q", tt.args, command, from, tt.command, tt.from)
		}
		c, _ = parse(t, append([]string{"acp"}, tt.args...)...)
		if command, from := c.ACP.checkOf(dir); command != tt.command || from != tt.from {
			t.Errorf("acp %v: %q found by %q, want %q by %q", tt.args, command, from, tt.command, tt.from)
		}
	}
	if command, from := (&agentFlags{Tools: "read,edit"}).checkOf(t.TempDir()); command != "" || from != "" {
		t.Errorf("an empty directory: %q found by %q", command, from)
	}
	var c cli
	p, err := kong.New(&c, kong.Vars{"models_usage": catalog.ModelsUsage, "embed_seqs": chatcli.Ints(chatcli.DefaultEmbedSeqs), "mtp": chatcli.MTPAuto})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Parse([]string{"run", "--check", "go vet", "--no-check"}); err == nil {
		t.Error("--check with --no-check parsed")
	}
}
