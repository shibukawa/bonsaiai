package flmdec

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"
)

// f35Deq4 is a q4_k chunk's w[r][c] as the overlay reads it (checked against FastFlowLM's own
// Qwen3.5-4B file: its q_proj's chunks dequantized this way match the release's rows to the
// rounding).
func f35Deq4(ch []byte, r, c int) float32 {
	g := c / 32
	S := math.Float32frombits(uint32(binary.LittleEndian.Uint16(ch[4608+2*r:])) << 16)
	M := math.Float32frombits(uint32(binary.LittleEndian.Uint16(ch[4672+2*r:])) << 16)
	q := ch[512+c*16+r/2] >> ((r & 1) * 4) & 15
	return S*float32(ch[g*32+r])*float32(q) + M*float32(ch[256+g*32+r])
}

func f35Deq8(ch []byte, r, c int) float32 {
	d := math.Float32frombits(uint32(binary.LittleEndian.Uint16(ch[2*((c/32)*32+r):])) << 16)
	return d * float32(int8(ch[512+c*32+r]))
}

func TestF35Chunks(t *testing.T) {
	rnd := rand.New(rand.NewPCG(1, 2))
	w := make([]float32, 32*256)
	for i := range w {
		w[i] = float32(rnd.NormFloat64() * 0.02)
	}
	c4, c8 := make([]byte, f35Q4K), make([]byte, f35Q8)
	f35Chunk4(c4, w, 256)
	f35Chunk8(c8, w, 256)
	var e4, e8, s float64
	for r := 0; r < 32; r++ {
		for c := 0; c < 256; c++ {
			v := float64(w[r*256+c])
			e4 += math.Pow(float64(f35Deq4(c4, r, c))-v, 2)
			e8 += math.Pow(float64(f35Deq8(c8, r, c))-v, 2)
			s += v * v
		}
	}
	if r4, r8 := math.Sqrt(e4/s), math.Sqrt(e8/s); r4 > 0.12 || r8 > 0.01 {
		t.Fatalf("relative error q4_k %.3f, q8_0 %.4f", r4, r8)
	} else {
		t.Logf("relative error q4_k %.4f, q8_0 %.5f", r4, r8)
	}
}

// TestF35Reorder checks the bands' order: band b's chunk c where reorder_cpy (2 bands) and
// reorder_cpy_lm_head (4) put it.
func TestF35Reorder(t *testing.T) {
	rows, cols := 128, 512
	w := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			w[r*cols+c] = float32(r)
		}
	}
	b2 := make([]byte, rows/32*cols/256*f35Q4K)
	f35Pack4(b2, w, rows, cols)
	bpr := cols / 256
	for b := 0; b < rows/32; b++ {
		for c := 0; c < bpr; c++ {
			o := ((b/2)*2*bpr + 2*c + b%2) * f35Q4K // bands pair by pair, chunk by chunk
			if v := f35Deq4(b2[o:], 5, 7); math.Abs(float64(v-float32(32*b+5))) > 0.5 {
				t.Fatalf("2-band order: band %d chunk %d holds %v", b, c, v)
			}
		}
	}
	f35PackHead(b2, w, rows, cols, nil)
	for b := 0; b < rows/32; b++ {
		for c := 0; c < bpr; c++ {
			o := ((b/4)*4*bpr + ((b/2)%2)*2*bpr + 2*c + b%2) * f35Q4K
			if v := f35Deq4(b2[o:], 5, 7); math.Abs(float64(v-float32(32*b+5))) > 0.5 {
				t.Fatalf("head order: band %d chunk %d holds %v", b, c, v)
			}
		}
	}
}
