package chat

import (
	"slices"
	"testing"
)

// TestModelAgent: a definition's agent settings are read, extends inherits them, and a file over
// the definitions changes the fields it gives and keeps the others.
func TestModelAgent(t *testing.T) {
	defer func() {
		if err := LoadModels(nil, false, nil); err != nil {
			t.Fatal(err)
		}
	}()
	defs := Definitions{Name: "test", YAML: []byte(`version: 1
models:
  my-frog:
    extends: FrogNano-4B
  gpt-oss-20b:
    agent: {steps: 40}
  LFM3-1.7B:
    agent: {rules: ["Answer in Japanese."], think: false}
`)}
	if err := LoadModelsWith(nil, []Definitions{defs}, false, nil); err != nil {
		t.Fatal(err)
	}
	frog, ok := Lookup("FrogNano-4B")
	if !ok || frog.Agent == nil || frog.Agent.Rules == nil || len(*frog.Agent.Rules) == 0 {
		t.Fatalf("FrogNano-4B's agent rules: %+v", frog.Agent)
	}
	mine, _ := Lookup("my-frog")
	if mine.Agent == nil || mine.Agent.Rules == nil || !slices.Equal(*mine.Agent.Rules, *frog.Agent.Rules) {
		t.Errorf("extends did not inherit the agent: %+v", mine.Agent)
	}
	oss, _ := Lookup("gpt-oss-20b")
	if a := oss.Agent; a == nil || a.Steps == nil || *a.Steps != 40 || a.ThinkBudget == nil || *a.ThinkBudget != 8192 {
		t.Errorf("gpt-oss-20b's agent over the file: %+v", a)
	}
	lfm, _ := Lookup("LFM3-1.7B")
	if a := lfm.Agent; a == nil || a.Think == nil || *a.Think || a.Rules == nil || (*a.Rules)[0] != "Answer in Japanese." {
		t.Errorf("LFM3-1.7B's agent: %+v", a)
	}
	plain, _ := Lookup("LFM3-VL-2B")
	if plain.Agent != nil {
		t.Errorf("a model without agent settings has %+v", plain.Agent)
	}
}
