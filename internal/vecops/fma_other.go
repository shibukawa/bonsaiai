//go:build !arm64

package vecops

func decaySubKernel(s, delta []float32, decay, ka float32) int { return 0 }

func addScaledKernel(s, delta []float32, ka float32) int { return 0 }
