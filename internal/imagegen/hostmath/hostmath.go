// Package hostmath is the arithmetic the image models' pipelines do on the host and their
// conversions share: bf16, the timestep's sinusoid, SiLU and the linear layers of the timestep's
// embedding and the modulations (rows in parallel, float64 sums).
package hostmath

import (
	"bytes"
	"encoding/binary"
	"math"
	"runtime"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// BF16 is x rounded to bfloat16 (to nearest, ties to even); a NaN stays a (quiet) NaN.
func BF16(x float32) uint16 {
	b := math.Float32bits(x)
	if b&0x7fffffff > 0x7f800000 {
		return uint16(b>>16) | 0x40
	}
	return uint16((b + 0x7fff + (b>>16)&1) >> 16)
}

// FromBF16 is the float32 of the bfloat16 h.
func FromBF16(h uint16) float32 { return math.Float32frombits(uint32(h) << 16) }

// RoundBF16 is x rounded to bf16 (BF16), as float32.
func RoundBF16(x float32) float32 { return FromBF16(BF16(x)) }

// ToBF16 is xs as little endian bf16 bytes.
func ToBF16(xs []float32) []byte {
	b := make([]byte, 2*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint16(b[2*i:], BF16(x))
	}
	return b
}

// BF16Reader is xs as little endian bf16 bytes to read (a safetensors.Out's Data).
func BF16Reader(xs []float32) *bytes.Reader { return bytes.NewReader(ToBF16(xs)) }

// FromBF16s are the float32s of the little endian bf16 values of b.
func FromBF16s(b []byte) []float32 {
	out := make([]float32, len(b)/2)
	vecops.BF16ToF32(out, b)
	return out
}

// SiLU is x times its sigmoid, in float64.
func SiLU(x []float32) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(float64(v) / (1 + math.Exp(-float64(v))))
	}
	return out
}

// Sinusoid is diffusers' get_timestep_embedding(t, dim, flip_sin_to_cos=True,
// downscale_freq_shift=0): the cosines, then the sines.
func Sinusoid(t float64, dim int) []float32 {
	half := dim / 2
	out := make([]float32, dim)
	for i := 0; i < half; i++ {
		a := t * math.Exp(-math.Log(10000)*float64(i)/float64(half))
		out[i] = float32(math.Cos(a))
		out[half+i] = float32(math.Sin(a))
	}
	return out
}

// Linear is w (out, len(x)) times x plus b (nil: none), the rows in parallel, each a float64 sum
// that starts at its bias.
func Linear(w, b, x []float32) []float32 {
	in := len(x)
	out := make([]float32, len(w)/in)
	rows(len(out), func(o int) {
		row := w[o*in : (o+1)*in]
		s := 0.0
		if b != nil {
			s = float64(b[o])
		}
		for i, v := range x {
			s += float64(row[i]) * float64(v)
		}
		out[o] = float32(s)
	})
	return out
}

// LinearBF16 is Linear of w's little endian bf16 values, decoded as they are multiplied (w may be
// a file the system maps: half the memory of its float32s).
func LinearBF16(w []byte, b, x []float32) []float32 {
	in := len(x)
	out := make([]float32, len(w)/2/in)
	rows(len(out), func(o int) {
		row := w[2*o*in : 2*(o+1)*in]
		s := 0.0
		if b != nil {
			s = float64(b[o])
		}
		for i, v := range x {
			s += float64(FromBF16(binary.LittleEndian.Uint16(row[2*i:]))) * float64(v)
		}
		out[o] = float32(s)
	})
	return out
}

// rows runs f on each of n rows, the rows split between GOMAXPROCS goroutines.
func rows(n int, f func(o int)) {
	var wg sync.WaitGroup
	p := runtime.GOMAXPROCS(0)
	per := (n + p - 1) / p
	for lo := 0; lo < n; lo += per {
		hi := min(lo+per, n)
		wg.Add(1)
		go func() {
			defer wg.Done()
			for o := lo; o < hi; o++ {
				f(o)
			}
		}()
	}
	wg.Wait()
}
