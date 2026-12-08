package chain

import (
	"context"
	"testing"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
)

func TestRunPartNPUBorrowedHead(t *testing.T) {
	p := &Part{head: &borrowedHead{last: new(bonsaiai.Buffer), out: new(bonsaiai.Buffer), rows: 1}}
	tr := &tier{moe: &moe{host: &experts.Host{}}}
	for _, tc := range []struct {
		name    string
		prewake string
		hasMoE  bool
	}{
		{"no MoE", "200", false},
		{"prewake off", "", true},
		{"prewake on", "200", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("BONSAIAI_DEV", "mxfp4.prewake="+tc.prewake)
			if err := tr.runPartNPU(context.Background(), p, tc.hasMoE); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestCanOverlapNext(t *testing.T) {
	ob := new(bonsaiai.Buffer)
	other := new(bonsaiai.Buffer)
	sharedPart := &Part{ins: []*bonsaiai.Buffer{other}}
	consumerPart := &Part{ins: []*bonsaiai.Buffer{other, ob}}
	nextMoEPart := &Part{ins: []*bonsaiai.Buffer{other}}

	tr := &tier{
		moe:    &moe{host: &experts.Host{}},
		moeAt:  map[*Part]int{nextMoEPart: 1},
		inputs: map[string]*bonsaiai.Buffer{"moe_o_0": ob},
	}

	if !tr.canOverlapNext(sharedPart, 0) {
		t.Fatal("expected independent next part (shared expert) to allow overlap")
	}
	if tr.canOverlapNext(consumerPart, 0) {
		t.Fatal("expected part consuming moe_o_0 to disallow overlap")
	}
	if tr.canOverlapNext(nextMoEPart, 0) {
		t.Fatal("expected part owning another MoE layer to disallow overlap")
	}
	if tr.canOverlapNext(nil, 0) {
		t.Fatal("expected nil next part to disallow overlap")
	}

	tr.moe.host = nil
	if tr.canOverlapNext(sharedPart, 0) {
		t.Fatal("expected non-host (NPU) MoE to disallow overlap")
	}
}
