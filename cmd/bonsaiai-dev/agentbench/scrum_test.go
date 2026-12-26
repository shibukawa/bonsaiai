package agentbench

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// A greenfield problem starts from its overlay alone, with go.mod in place of go.mod.seed; the
// copy that is scored drops the agent's own tests, and counts the hidden tests that pass.
func TestScrumGreenfield(t *testing.T) {
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("no go")
	}
	ex, err := load("", Problem{ID: "scrum/greenfield-items", Lang: "scrum", Name: "greenfield-items", Tier: "greenfield"})
	if err != nil {
		t.Fatal(err)
	}
	tr, _ := track("scrum")
	if p := ex.Prompt(); !strings.Contains(p, "NewHandler") || !strings.Contains(p, "standard library") {
		t.Errorf("prompt:\n%s", p)
	}
	dir := t.TempDir()
	work := filepath.Join(dir, "work")
	if err := prepare(ex, tr, work); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"go.mod", "AGENTS.md"} {
		if _, err := os.Stat(filepath.Join(work, f)); err != nil {
			t.Errorf("start: %v", err)
		}
	}
	if _, err := os.Stat(filepath.Join(work, "go.mod.seed")); err == nil {
		t.Error("start: go.mod.seed is there")
	}
	// the agent writes the solution, and a test of its own that fails
	if err := ex.Scrum.solve(work); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(work, "mine_test.go"), []byte("package scrum\n\nimport \"testing\"\n\nfunc TestMine(t *testing.T) { t.Fatal(\"mine\") }\n"), 0o644)
	if testsChanged(ex, work) {
		t.Error("tests changed: the start has none")
	}
	s, err := score(context.Background(), ex, tr, work, filepath.Join(dir, "score"))
	if err != nil {
		t.Fatal(err)
	}
	if !s.Passed || s.TestsTotal == 0 || s.TestsPassed != s.TestsTotal {
		t.Errorf("score: %+v", s)
	}
	// a solution that does not build passes none
	os.WriteFile(filepath.Join(work, "broken.go"), []byte("package scrum\n\nfunc broken() { undefined() }\n"), 0o644)
	if s, err := score(context.Background(), ex, tr, work, filepath.Join(dir, "score")); err != nil || s.Passed || s.TestsPassed != 0 || s.TestsTotal == 0 {
		t.Errorf("broken: %+v, %v", s, err)
	}
}

func TestPassedOf(t *testing.T) {
	out := "=== RUN   TestA\n=== RUN   TestA/x\n    --- PASS: TestA/x (0.00s)\n    --- FAIL: TestA/y (0.00s)\n--- FAIL: TestA (0.00s)\n--- PASS: TestSeed (0.00s)\n--- PASS: TestB (0.01s)\n"
	if n := passedOf(out, []string{"TestA", "TestB"}); n != 2 {
		t.Errorf("passedOf = %d, want 2", n)
	}
}
