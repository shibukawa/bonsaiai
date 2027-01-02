package chain

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm/experts"
)

// models.yaml's experts_swap gives the fields it names; the others take their defaults, and
// BONSAIAI_DEV's moe.swap items go over it.
func TestNearOf(t *testing.T) {
	t.Setenv("BONSAIAI_DEV", "")
	if got := nearOf(experts.Swap{Experts: 3, Margin: 0.3}); got != (experts.Swap{Experts: 3, Look: 4, Margin: 0.3, Rows: 1}) {
		t.Errorf("models.yaml's {experts: 3, margin: 0.3}: %+v", got)
	}
	if got := nearOf(experts.Swap{}); got.Experts != 0 {
		t.Errorf("none: %+v", got)
	}
	t.Setenv("BONSAIAI_DEV", "moe.swap=0")
	if got := nearOf(experts.Swap{Experts: 3, Margin: 0.3}); got.Experts != 0 {
		t.Errorf("moe.swap=0 over models.yaml's: %+v", got)
	}
	t.Setenv("BONSAIAI_DEV", "moe.swap=2,moe.swap-margin=0.1,moe.swap-rows=8")
	if got := nearOf(experts.Swap{}); got != (experts.Swap{Experts: 2, Look: 4, Margin: 0.1, Rows: 8}) {
		t.Errorf("BONSAIAI_DEV alone: %+v", got)
	}
}
