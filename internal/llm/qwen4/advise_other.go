//go:build !unix

package qwen4

// adviseRandom does nothing where there is no madvise.
func adviseRandom([]byte) {}
