package main

import (
	"testing"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// TestModelsParse checks that models lists without a subcommand (a kind for it too), that
// prepare takes no model (the required ones then), and that required is what generate runs by
// default.
func TestModelsParse(t *testing.T) {
	parse := func(args ...string) (*cli, string) {
		t.Helper()
		var c cli
		p, err := kong.New(&c, kong.Vars{"models_usage": catalog.ModelsUsage, "onset": "0.5", "frame": "0.3", "min_note": "127", "melodia": "true"})
		if err != nil {
			t.Fatal(err)
		}
		k, err := p.Parse(args)
		if err != nil {
			t.Fatalf("%v: %v", args, err)
		}
		return &c, k.Command()
	}
	c, _ := parse("generate", "jazz")
	if c.Generate.Model != required[0] {
		t.Errorf("required %v, generate runs %s", required, c.Generate.Model)
	}
	if _, cmd := parse("models"); cmd != "models brief" {
		t.Errorf("models: %s", cmd)
	}
	if c, cmd := parse("models", "sfx"); cmd != "models brief <kind>" || c.Models.Brief.Kind != "sfx" {
		t.Errorf("models sfx: %s %q", cmd, c.Models.List.Kind)
	}
	if _, cmd := parse("models", "list"); cmd != "models list" {
		t.Errorf("models list: %s", cmd)
	}
	if c, cmd := parse("models", "prepare"); cmd != "models prepare" || len(c.Models.Prepare.Models) != 0 {
		t.Errorf("models prepare: %s %v", cmd, c.Models.Prepare.Models)
	}
}
