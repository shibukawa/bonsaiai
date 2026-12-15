//go:build !windows

package flux2klein

func memoryGiB() (private, commit float64) { return 0, 0 }
