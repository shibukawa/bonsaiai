//go:build !amd64

package flmdec

func PackBF16(dst []uint16, src []float32) { PackBF16Go(dst, src) }

func mulAdd(dst, a, b []float32) { mulAddGo(dst, a, b) }
