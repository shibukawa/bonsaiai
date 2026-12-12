package main

import (
	"slices"
	"testing"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/chatcli"
)

func parse(t *testing.T, args ...string) (*cli, string) {
	t.Helper()
	var c cli
	p, err := kong.New(&c, kong.Vars{"models_usage": catalog.ModelsUsage,
		"embed_seqs": chatcli.Ints(chatcli.DefaultEmbedSeqs), "mtp": chatcli.MTPAuto})
	if err != nil {
		t.Fatal(err)
	}
	k, err := p.Parse(args)
	if err != nil {
		t.Fatalf("%v: %v", args, err)
	}
	return &c, k.Command()
}

// The task is the command when none is named, so that bonsaiai-agent TASK runs it; run names it.
func TestParse(t *testing.T) {
	c, cmd := parse(t)
	if cmd != "run" || len(c.Task.Task) != 0 || c.Task.Model != chatcli.AgentRequired[0] || c.Task.Yes {
		t.Errorf("no arguments: %s %+v", cmd, c.Task)
	}
	c, cmd = parse(t, "-C", ".", "--yes", "fix", "the", "bug")
	if cmd != "run <task>" || !slices.Equal(c.Task.Task, []string{"fix", "the", "bug"}) || !c.Task.Yes || c.Task.N != 2048 {
		t.Errorf("a task: %s %+v", cmd, c.Task)
	}
	c, cmd = parse(t, "run", "--check", "go test ./...", "--", "make the tests pass")
	if cmd != "run <task>" || !slices.Equal(c.Task.Task, []string{"make the tests pass"}) || c.Task.Check != "go test ./..." {
		t.Errorf("run: %s %+v", cmd, c.Task)
	}
	c, _ = parse(t, "opencode", "-m", "chat", "--", "run", "-m", "x")
	if !slices.Equal(c.OpenCode.openCodeArgs(), []string{"run", "-m", "x"}) || c.OpenCode.Model != "chat" {
		t.Errorf("opencode: %+v", c.OpenCode)
	}
	c, _ = parse(t, "opencode", "-m", "LFM3-1.7B,plamo-embedding-1b", "--no-sparse")
	// --tier not given: the model's definition, else auto (loadChat)
	if c.OpenCode.Listen != "" || c.OpenCode.Sparse || c.OpenCode.Tier != nil {
		t.Errorf("opencode: %+v", c.OpenCode)
	}
	c, cmd = parse(t, "acp", "-m", "Qwen3-1.7B", "--allow", "go *")
	if cmd != "acp" || c.ACP.Model != "Qwen3-1.7B" || c.ACP.Allow != "go *" || c.ACP.Yes || !c.ACP.Notes {
		t.Errorf("acp: %s %+v", cmd, c.ACP)
	}
}

// TestModelsParse checks that models lists without a subcommand, and that prepare and download
// take no model (the required one then).
func TestModelsParse(t *testing.T) {
	if _, cmd := parse(t, "models"); cmd != "models brief" {
		t.Errorf("models: %s", cmd)
	}
	if c, cmd := parse(t, "models", "prepare"); cmd != "models prepare" || len(c.Models.Prepare.Models) != 0 {
		t.Errorf("models prepare: %s %v", cmd, c.Models.Prepare.Models)
	}
}
