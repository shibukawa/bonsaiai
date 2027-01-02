//go:build !amd64

package flmdec

func bfKernel(a, b []uint32, c []float32, kp, ldc int) { bfKernelGo(a, b, c, kp, ldc) }
