package chain

import (
	"testing"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
)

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
