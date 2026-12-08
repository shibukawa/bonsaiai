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

func TestParse(t *testing.T) {
	c, cmd := parse(t)
	if cmd != "chat" || c.Chat.Prompt != "" || c.Chat.Model != "LFM3-1.7B" || c.Chat.Think != nil || !c.Chat.Sparse {
		t.Errorf("no arguments: %s %+v", cmd, c.Chat)
	}
	c, cmd = parse(t, "-m", "translate", "--no-think", "桜が満開です。")
	if cmd != "chat <prompt>" || c.Chat.Prompt != "桜が満開です。" || c.Chat.Model != "translate" || c.Chat.Think == nil || *c.Chat.Think {
		t.Errorf("a prompt: %s %+v", cmd, c.Chat)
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

// TestModelsParse checks that models lists without a subcommand, that prepare and download take
// no model (the required ones then), and that the required model is what chat runs by default.
func TestModelsParse(t *testing.T) {
	c, cmd := parse(t)
	if c.Chat.Model != chatcli.Required[0] {
		t.Errorf("required %v, chat runs %s", chatcli.Required, c.Chat.Model)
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
