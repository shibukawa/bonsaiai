package vecops

import (
	"math"
	"math/rand"
	"testing"
)

// TestAddF16 checks the kernels against the Go sums bit for bit, on every half precision value
// but the NaNs, at lengths around the kernels' blocks and at offsets the blocks do not align to.
func TestAddF16(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	var halves []uint16
	for h := range 1 << 16 {
		if h&0x7fff <= 0x7c00 { // not a NaN
			halves = append(halves, uint16(h))
		}
	}
	rng.Shuffle(len(halves), func(i, j int) { halves[i], halves[j] = halves[j], halves[i] })
	for _, n := range []int{0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 100, 512, 1024, len(halves)} {
		for _, off := range []int{0, 1} {
			src := make([]byte, 2*(n+off))
			for i := range n {
				h := halves[(i*7+off)%len(halves)]
				src[2*(i+off)], src[2*(i+off)+1] = byte(h), byte(h>>8)
			}
			acc := make([]float32, n+off)
			want := make([]float32, n+off)
			for i := range acc {
				acc[i] = float32(rng.NormFloat64()) * 100
				want[i] = acc[i]
			}
			for i := off; i < n+off; i++ {
				want[i] += F16Value(uint16(src[2*i]) | uint16(src[2*i+1])<<8)
			}
			AddF16(acc[off:], src[2*off:])
			for i := range acc {
				if math.Float32bits(acc[i]) != math.Float32bits(want[i]) {
					t.Fatalf("n=%d off=%d: [%d] = %v, want %v", n, off, i, acc[i], want[i])
				}
			}
		}
	}
}

func BenchmarkAddF16(b *testing.B) {
	acc := make([]float32, 1024)
	src := make([]byte, 2*len(acc))
	for i := range acc {
		h := F16Bits(float32(i%97) / 97)
		src[2*i], src[2*i+1] = byte(h), byte(h>>8)
	}
	b.SetBytes(int64(len(src)))
	for b.Loop() {
		AddF16(acc, src)
	}
}
