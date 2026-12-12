package flmdec

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"testing"
)

// TestQuantizeQ8Python checks QuantizeQ8 against tools/amd's iron_q4.quantize8 on the same
// weights (FLMDEC_Q8: a directory holding w.bin, 128 x 512 float32, and q.bin, its quantize8).
func TestQuantizeQ8Python(t *testing.T) {
	dir := os.Getenv("FLMDEC_Q8")
	if dir == "" {
		t.Skip("FLMDEC_Q8 unset")
	}
	b, err := os.ReadFile(dir + "/w.bin")
	if err != nil {
		t.Fatal(err)
	}
	want, err := os.ReadFile(dir + "/q.bin")
	if err != nil {
		t.Fatal(err)
	}
	w := make([]float32, len(b)/4)
	for i := range w {
		w[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	if got := QuantizeQ8(w, 128, 512); !bytes.Equal(got, want) {
		n := 0
		for i := range got {
			if got[i] != want[i] {
				n++
			}
		}
		t.Fatalf("%d of %d bytes differ", n, len(got))
	}
}
