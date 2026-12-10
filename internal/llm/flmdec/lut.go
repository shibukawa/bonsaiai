package flmdec

import (
	"math"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/f32"
)

// The activations of bf16 values by table. What a prompt's pass puts through a sigmoid or a SiLU
// is bf16 (the device's rows, or rows rounded to it first): 65536 values, so the function is a
// table of them (256 KB, read by the value's bits) and no exponential: a pass of 1024 tokens took
// 1.1 G of them, a second of CPU. The tables are made with f32's own functions, so a value's
// result is the one they give it.
var bfTab struct {
	once             sync.Once
	sig, silu, siluR [1 << 16]float32
	siluBits         [1 << 16]uint16
}

func bfTabs() {
	bfTab.once.Do(func() {
		x := make([]float32, 1<<16)
		for i := range x {
			x[i] = math.Float32frombits(uint32(i) << 16)
		}
		f32.Sigmoid(bfTab.sig[:], x)
		f32.SiLU(bfTab.silu[:], x)
		PackBF16(bfTab.siluBits[:], bfTab.silu[:])
		for i, b := range bfTab.siluBits {
			bfTab.siluR[i] = math.Float32frombits(uint32(b) << 16)
		}
	})
}

// SigmoidBF16 writes the sigmoid of src's bf16 values into dst.
func SigmoidBF16(dst []float32, src []uint16) {
	bfTabs()
	t := &bfTab.sig
	dst = dst[:len(src)]
	for i, v := range src {
		dst[i] = t[v]
	}
}

// SiLUBF16 writes the SiLU of src's bf16 values into dst.
func SiLUBF16(dst []float32, src []uint16) {
	bfTabs()
	t := &bfTab.silu
	dst = dst[:len(src)]
	for i, v := range src {
		dst[i] = t[v]
	}
}

// SiLURoundBF16 writes the SiLU of src's bf16 values, rounded to bf16, into dst.
func SiLURoundBF16(dst []float32, src []uint16) {
	bfTabs()
	t := &bfTab.siluR
	dst = dst[:len(src)]
	for i, v := range src {
		dst[i] = t[v]
	}
}

// SiLUBits writes the SiLU of src's bf16 values, rounded to bf16, into dst as bf16.
func SiLUBits(dst, src []uint16) {
	bfTabs()
	t := &bfTab.siluBits
	dst = dst[:len(src)]
	for i, v := range src {
		dst[i] = t[v]
	}
}
