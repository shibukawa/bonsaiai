package onnx

import (
	"math"
	"path/filepath"
	"testing"
)

// An int64 tensor holding MaxInt64 (a Slice's end "to the end" of PyTorch's exports, 2^63 as the
// float64 it is in memory) comes back from a part file as MaxInt64, not MinInt64 (an empty slice:
// EfficientSAM's decoder gave masks of no candidates).
func TestPartInt64Extremes(t *testing.T) {
	want := []float64{math.MaxInt64, math.MinInt64, -1, 0, 3}
	g := &Graph{Init: map[string]*Tensor{"ends": {Shape: []int{len(want)}, Type: Int64, F: want}}}
	path := filepath.Join(t.TempDir(), "x"+PartExt)
	if err := WritePart(path, Part{Graph: g}); err != nil {
		t.Fatal(err)
	}
	p, err := ReadPart(path)
	if err != nil {
		t.Fatal(err)
	}
	got := p.Graph.Init["ends"].Values()
	for i, w := range want {
		if got[i] != w {
			t.Errorf("value %d: %v, want %v", i, got[i], w)
		}
	}
	if saturateInt64(math.Ldexp(1, 63)) != math.MaxInt64 || saturateInt64(-math.Ldexp(1, 64)) != math.MinInt64 {
		t.Error("saturateInt64")
	}
}
