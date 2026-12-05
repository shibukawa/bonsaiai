//go:build !arm64

package mxfp4

func rowsNVKernel(out []float32, w, s []byte, v *Vec) bool { return false }
func rowsQ8Kernel(out []float32, w, s []byte, v *Vec) bool { return false }

func mmNV28Kernel(w, s []byte, p *[4]pairVec, g float32, out *[16]float32) bool { return false }
func rowsQ2Kernel(out []float32, w, s []byte, v *Vec) bool                      { return false }
