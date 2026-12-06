package chat

import (
	"path/filepath"
	"testing"
)

// Every experts models.yaml names is a plan of the model's recipe, and Qwen4-35B-A3B's follow
// the machine's memory.
func TestExpertsPlans(t *testing.T) {
	for _, m := range Catalog {
		names := []string{m.Run.Experts}
		for _, v := range m.Variants {
			names = append(names, v.Run.Experts)
		}
		for _, n := range names {
			if _, err := lowbitPlan(Setup{Name: m.Name, Repo: m.Source(), Experts: n}); err != nil {
				t.Errorf("%s: %v", m.Name, err)
			}
		}
	}
	m, ok := Lookup("Qwen4-35B-A3B")
	if !ok {
		t.Fatal("no Qwen4-35B-A3B")
	}
	for gb, want := range map[int]string{16: "2bit", 24: "3bit", 32: ExpertsMXFP4, 64: ExpertsMXFP4} {
		if got := m.On(gb).Run.Experts; got != want {
			t.Errorf("Qwen4-35B-A3B on %d GB: experts %q, want %q", gb, got, want)
		}
	}
	p, err := lowbitPlan(Setup{Name: m.Name, Repo: m.Source(), Experts: "2bit"})
	if err != nil || p != "0-3:q2i/q3k,4-7:q3k/q3k,8-15:q2i/q3k,16-27:q3k/q3k,28-31:q2i/q3k,32-39:q3k/q3k" {
		t.Errorf("2bit is %q (%v)", p, err)
	}
	if _, err := lowbitPlan(Setup{Name: m.Name, Repo: m.Source(), Experts: "1bit"}); err == nil {
		t.Error("a plan of no such name taken")
	}
	if d := LowbitDir("Qwen/Qwen4-35B-A3B@abc", "2bit"); filepath.Base(d) != "2bit" || filepath.Base(filepath.Dir(d)) != "Qwen4-35B-A3B" {
		t.Errorf("LowbitDir %s", d)
	}
}

// Qwen4-35B-A3B's recipe lets it check a draft a call (routed_draft, read as Prepare reads it).
func TestRoutedDraft(t *testing.T) {
	m, ok := Lookup("Qwen4-35B-A3B")
	if !ok {
		t.Fatal("no Qwen4-35B-A3B")
	}
	if v := RecipeValue(m.Name, m.Source(), "coreai", "routed_draft"); v != "2" {
		t.Errorf("routed_draft %q, want 2 (a string: RecipeValue reads strings)", v)
	}
}
