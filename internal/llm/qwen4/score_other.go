//go:build !arm64

package qwen4

func scoreKernel(dst, keys, q []float32, heads, d int, scale float32) bool { return false }
