package vecops

//go:noescape
func decaySubNEON(s, delta *float32, n int, decay, ka float32)

//go:noescape
func addScaledNEON(s, delta *float32, n int, ka float32)

func decaySubKernel(s, delta []float32, decay, ka float32) int {
	n := len(s) &^ 15
	if n > 0 {
		decaySubNEON(&s[0], &delta[0], n, decay, ka)
	}
	return n
}

func addScaledKernel(s, delta []float32, ka float32) int {
	n := len(s) &^ 15
	if n > 0 {
		addScaledNEON(&s[0], &delta[0], n, ka)
	}
	return n
}
