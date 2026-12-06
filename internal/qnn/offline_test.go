//go:build windows && arm64

package qnn

import (
	"math"
	"os"
	"testing"
)

// TestOfflineRun loads the context binary at QV_OFFLINE_IN on this machine's HTP (the driver's
// HNRD, as bonsaiai runs) and checks its output against the CPU's. BONSAIAI_TEST_NPU.
func TestOfflineRun(t *testing.T) {
	path := os.Getenv("QV_OFFLINE_IN")
	if path == "" {
		t.Skip("QV_OFFLINE_IN not set")
	}
	b := npu(t)
	defer b.Close()
	bin, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("validate: %v", b.ValidateBinary(bin))
	c, err := b.LoadContext(bin)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer c.Close()
	g, err := c.Retrieve("offline")
	if err != nil {
		t.Fatal(err)
	}
	// the tensors as the graph was built (the binary's ids are those of the build)
	sc, err := b.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer sc.Close()
	_, in, out := offlineGraph(t, sc)
	x, want := offlineWant()
	xb, yb := f16(x), make([]byte, 2*len(want))
	ins, outs := []Tensor{*in}, []Tensor{*out}
	ins[0].SetBuffer(xb)
	outs[0].SetBuffer(yb)
	if err := g.Execute(ins, outs); err != nil {
		t.Fatalf("execute: %v", err)
	}
	got := fromF16(yb)
	var num, den float64
	for i := range want {
		d := float64(got[i] - want[i])
		num, den = num+d*d, den+float64(want[i])*float64(want[i])
	}
	rel := math.Sqrt(num / den)
	t.Logf("relative error against the CPU %.4g (y[0] %v, want %v)", rel, got[0], want[0])
	if rel > 0.01 {
		t.Errorf("relative error %.4g", rel)
	}
}
