package vecops

// DecaySub scales s by decay and takes ka times the scaled s from delta, element by element:
// s[e] *= decay; delta[e] -= ka * s[e]. delta must be as long as s. A Gated DeltaNet's state row
// replayed on the host (internal/llm/qwen35's ReplayState): its first pass.
func DecaySub(s, delta []float32, decay, ka float32) {
	_ = delta[:len(s)]
	done := decaySubKernel(s, delta, decay, ka)
	for e := done; e < len(s); e++ {
		v := s[e] * decay
		s[e] = v
		delta[e] -= ka * v
	}
}

// AddScaled adds ka times delta to s: s[e] += ka * delta[e]; delta must be as long as s.
func AddScaled(s, delta []float32, ka float32) {
	_ = delta[:len(s)]
	done := addScaledKernel(s, delta, ka)
	for e := done; e < len(s); e++ {
		s[e] += ka * delta[e]
	}
}
