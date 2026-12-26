package flmdec

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"io"
	"math"
	"os"
	"testing"
)

// TestQ41Gold checks packQ41 and unpackQ41 against FastFlowLM's q4_1_quantize_pack
// (testdata/g4_q41.bin.gz: a 64 x 512 matrix, its packed bytes and the values the kernel rebuilds;
// made by its fused_prefill/host/cpu_q4_1.hpp).
func TestQ41Gold(t *testing.T) {
	f, err := os.Open("testdata/g4_q41.bin.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := io.ReadAll(zr)
	if err != nil {
		t.Fatal(err)
	}
	const rows, cols = 64, 512
	w := make([]float32, rows*cols)
	for i := range w {
		w[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	want := raw[4*rows*cols : 4*rows*cols+rows*cols*5/8]
	got := make([]byte, len(want))
	packQ41(got, w, rows, cols, q41MinMax)
	if !bytes.Equal(got, want) {
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("byte %d %#x, FastFlowLM's %#x", i, got[i], want[i])
			}
		}
	}
	deq := make([]float32, rows*cols)
	unpackQ41(deq, got, rows, cols)
	d16 := raw[4*rows*cols+len(want):]
	for i := range deq {
		if bf16f(binary.LittleEndian.Uint16(d16[2*i:])) != deq[i] {
			t.Fatalf("value %d %g, FastFlowLM's %g", i, deq[i], bf16f(binary.LittleEndian.Uint16(d16[2*i:])))
		}
	}
}

// TestQ41Fit checks that q41Fit's error is never above min/max's, and that it puts a q4_0 grid's
// values back but for the kernel's rounding down (a unit in the last place of bf16 at most).
func TestQ41Fit(t *testing.T) {
	var q [32]byte
	x := make([]float32, 32)
	for i := range x {
		x[i] = float32(math.Sin(float64(i)*1.7)) * 0.03
	}
	d, m := q41MinMax(x, &q)
	e0 := q41Err(x, bf16f(d), bf16f(m), &q)
	d, m = q41Fit(x, &q)
	if e := q41Err(x, bf16f(d), bf16f(m), &q); e > e0 {
		t.Errorf("fit error %g, min/max's %g", e, e0)
	}
	step := bf16f(bf16(0.004))
	for i := range x {
		x[i] = bf16f(bf16(step * float32(i%16-8)))
	}
	d, m = q41Fit(x, &q)
	for i, v := range x {
		r := bf16Floor(float32(math.FMA(float64(q[i]), float64(bf16f(d)), float64(bf16f(m)))))
		if math.Abs(float64(r-v)) > math.Abs(float64(v))/128+1e-9 {
			t.Errorf("q4_0 grid: value %d %g rebuilt %g (d %g m %g)", i, v, r, bf16f(d), bf16f(m))
		}
	}
}
