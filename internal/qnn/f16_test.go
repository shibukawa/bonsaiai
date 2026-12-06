//go:build windows || arm64

package qnn

import (
	"encoding/binary"

	"github.com/shibukawa/bonsaiai/internal/vecops"
)

func f16(v []float32) []byte {
	b := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(b[2*i:], vecops.F16Bits(x))
	}
	return b
}

func fromF16(b []byte) []float32 {
	v := make([]float32, len(b)/2)
	for i := range v {
		v[i] = vecops.F16Value(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return v
}

func fp16Config() HTPGraphConfig {
	c := HTPGraphConfig{Option: HTPGraphPrecision}
	c.U[0] = PrecisionFloat16
	return c
}
