package main

import (
	"slices"
	"testing"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

func parse(t *testing.T, args ...string) (*cli, string) {
	t.Helper()
	var c cli
	p, err := kong.New(&c, kong.Vars{"models_usage": catalog.ModelsUsage,
		"embed_seqs": ints(defaultEmbedSeqs), "mtp": mtpAuto})
	if err != nil {
		t.Fatal(err)
	}
	k, err := p.Parse(args)
	if err != nil {
		t.Fatalf("%v: %v", args, err)
	}
	return &c, k.Command()
}

func TestParse(t *testing.T) {
	c, cmd := parse(t)
	if cmd != "chat" || c.Chat.Prompt != "" || c.Chat.Model != "LFM3-1.7B" || c.Chat.Think != nil || !c.Chat.Sparse {
		t.Errorf("no arguments: %s %+v", cmd, c.Chat)
	}
	c, cmd = parse(t, "-m", "translate", "--no-think", "桜が満開です。")
	if cmd != "chat <prompt>" || c.Chat.Prompt != "桜が満開です。" || c.Chat.Model != "translate" || c.Chat.Think == nil || *c.Chat.Think {
		t.Errorf("a prompt: %s %+v", cmd, c.Chat)
	}
	c, _ = parse(t, "agent", "-C", ".", "--yes", "fix", "the", "bug")
	if !slices.Equal(c.Agent.Task, []string{"fix", "the", "bug"}) || !c.Agent.Yes || c.Agent.N != 2048 {
		t.Errorf("agent: %+v", c.Agent)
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
	// given, also as nothing (no shorter caches)
	c, _ = parse(t, "chat", "--tier", "2048", "hello")
	if c.Chat.Tier == nil || *c.Chat.Tier != "2048" {
		t.Errorf("--tier 2048: %v", c.Chat.Tier)
	}
	c, _ = parse(t, "chat", "--tier=", "hello")
	if c.Chat.Tier == nil || *c.Chat.Tier != "" {
		t.Errorf("--tier=: %v", c.Chat.Tier)
	}
}

func TestIsPath(t *testing.T) {
	for name, want := range map[string]bool{
		"LFM3-1.7B": false, "translate": false, "LiquidAI/LFM3-1.7B": false, "chat:16g": false,
		"~/models/LFM3-1.7B.amd-npu2": true, "./x": true, "/abs/x": true, "a/b/c": true,
	} {
		if isPath(name) != want {
			t.Errorf("isPath(%q) = %v", name, !want)
		}
	}
}

// TestModelsParse checks that models lists without a subcommand, that prepare and download take
// no model (the required ones then), and that required is what chat and agent run by default.
func TestModelsParse(t *testing.T) {
	c, cmd := parse(t)
	if c.Chat.Model != required[0] || c.Agent.Model != required[0] {
		t.Errorf("required %v, chat runs %s and agent %s", required, c.Chat.Model, c.Agent.Model)
	}
	if _, cmd = parse(t, "models"); cmd != "models brief" {
		t.Errorf("models: %s", cmd)
	}
	if c, cmd = parse(t, "models", "prepare"); cmd != "models prepare" || len(c.Models.Prepare.Models) != 0 {
		t.Errorf("models prepare: %s %v", cmd, c.Models.Prepare.Models)
	}
	if c, cmd = parse(t, "models", "download", "-y", "gemma4"); cmd != "models download <model>" || !slices.Equal(c.Models.Download.Models, []string{"gemma4"}) || !c.Models.Download.Yes {
		t.Errorf("models download: %s %+v", cmd, c.Models.Download)
	}
}
