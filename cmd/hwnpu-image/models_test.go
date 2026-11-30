package main

import (
	"testing"

	"github.com/alecthomas/kong"
)

// TestModelsParse checks that models lists without a subcommand (a kind for it too), that
// prepare takes no model (the required ones then), and that required is what generate runs by
// default.
func TestModelsParse(t *testing.T) {
	parse := func(args ...string) (*cli, string) {
		t.Helper()
		var c cli
		p, err := kong.New(&c)
		if err != nil {
			t.Fatal(err)
		}
		k, err := p.Parse(args)
		if err != nil {
			t.Fatalf("%v: %v", args, err)
		}
		return &c, k.Command()
	}
	c, _ := parse("generate", "a cat")
	if c.Generate.Model != required[0] {
		t.Errorf("required %v, generate runs %s", required, c.Generate.Model)
	}
	if _, cmd := parse("models"); cmd != "models brief" {
		t.Errorf("models: %s", cmd)
	}
	if c, cmd := parse("models", "depth"); cmd != "models brief <kind>" || c.Models.Brief.Kind != "depth" {
		t.Errorf("models depth: %s %q", cmd, c.Models.List.Kind)
	}
	if _, cmd := parse("models", "list"); cmd != "models list" {
		t.Errorf("models list: %s", cmd)
	}
	if c, cmd := parse("models", "prepare"); cmd != "models prepare" || len(c.Models.Prepare.Models) != 0 {
		t.Errorf("models prepare: %s %v", cmd, c.Models.Prepare.Models)
	}
	if got := (ModelsPrepareCmd{}).options().Models; len(got) != 1 || got[0] != required[0] {
		t.Errorf("models prepare prepares %v", got)
	}
}
