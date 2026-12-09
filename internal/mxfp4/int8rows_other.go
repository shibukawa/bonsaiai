//go:build !arm64

package mxfp4

func mmI8Kernel(w0, w1 []int8, ws0, ws1 []float32, p *[4]pairVec, nb int, out *[16]float32) {}
