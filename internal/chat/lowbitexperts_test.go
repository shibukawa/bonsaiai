package chat

import (
	"cmp"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/recipe"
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
	// models.yaml's plans are its recipe's, which builders write the packs with
	f, err := recipe.Get()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range Catalog {
		for name, p := range m.ExpertsPlans {
			if rp, ok := f.ExpertsPlan(cmp.Or(m.Recipe, m.Name), name); !ok || rp != p {
				t.Errorf("%s: experts_plans %s is %q, the recipe's apple.experts %q", m.Name, name, p, rp)
			}
		}
	}
	m, ok := Lookup("Qwen4-35B-A3B")
	if !ok {
		t.Fatal("no Qwen4-35B-A3B")
	}
	// a run of the pinned exports reads no recipe: the plan from models.yaml
	recipe.Set(&recipe.File{Version: 1, Models: map[string]recipe.Model{}})
	p, err := lowbitPlan(Setup{Name: m.Name, Repo: m.Source(), Experts: "2bit"})
	recipe.Set(nil)
	if err != nil || p != m.ExpertsPlans["2bit"] {
		t.Errorf("without the recipes, 2bit is %q (%v)", p, err)
	}
	for gb, want := range map[int]string{16: "2bit", 24: "3bit", 32: "3bit", 48: ExpertsMXFP4, 64: ExpertsMXFP4} {
		if got := m.On(gb).Run.Experts; got != want {
			t.Errorf("Qwen4-35B-A3B on %d GB: experts %q, want %q", gb, got, want)
		}
	}
	p, err = lowbitPlan(Setup{Name: m.Name, Repo: m.Source(), Experts: "2bit"})
	if err != nil || p != "0-3:q2i/q3k,4-7:q3k/q3k,8-15:q2i/q3k,16-27:q3k/q3k,28-31:q2i/q3k,32-39:q3k/q3k" {
		t.Errorf("2bit is %q (%v)", p, err)
	}
	if _, err := lowbitPlan(Setup{Name: m.Name, Repo: m.Source(), Experts: "1bit"}); err == nil {
		t.Error("a plan of no such name taken")
	}
	// Nemotron-Labs-Cascade-3-30B-A3B: 2bit on 16 GB, 3bit from 24 GB, and its choice near memory
	nm, ok := Lookup("Nemotron-Labs-Cascade-3-30B-A3B")
	if !ok {
		t.Fatal("no Nemotron-Labs-Cascade-3-30B-A3B")
	}
	for gb, want := range map[int]string{16: "2bit", 24: "3bit", 48: "3bit"} {
		if got := nm.On(gb).Run.Experts; got != want {
			t.Errorf("Nemotron-Labs-Cascade-3-30B-A3B on %d GB: experts %q, want %q", gb, got, want)
		}
	}
	if s := nm.ExpertsSwap; s.Experts != 3 || s.Margin != 0.3 || s.Look != 0 || s.Rows != 0 {
		t.Errorf("Nemotron-Labs-Cascade-3-30B-A3B's experts_swap %+v", s)
	}
	if m.ExpertsSwap != (catalog.ExpertsSwap{}) {
		t.Errorf("Qwen4-35B-A3B has an experts_swap %+v", m.ExpertsSwap)
	}
	if d := LowbitDir("Qwen/Qwen4-35B-A3B@abc", "2bit"); filepath.Base(d) != "2bit" || filepath.Base(filepath.Dir(d)) != "Qwen4-35B-A3B" {
		t.Errorf("LowbitDir %s", d)
	}
}
