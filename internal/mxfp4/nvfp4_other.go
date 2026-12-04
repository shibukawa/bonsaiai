//go:build !arm64

package mxfp4

func rowsNVKernel(out []float32, w, s []byte, v *Vec) bool { return false }
func rowsQ8Kernel(out []float32, w, s []byte, v *Vec) bool { return false }
