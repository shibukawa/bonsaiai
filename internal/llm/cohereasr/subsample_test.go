package cohereasr

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// rounded reads the weights rounded to fp16, as the reference (f16) takes them.
type rounded struct{ llm.Weights }

func (w rounded) Get(name string) ([]float32, []int, error) {
	v, s, err := w.Weights.Get(name)
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(r16(float64(x)))
	}
	return out, s, err
}

// The host's subsampler (tools/amd/iron_cohere_asr.py's input) over the clip's frames alone,
// through pre_encode.out, is the reference's input of block 0 at the clip's positions: the
// stages' masks and the program's padding after the clip change none of them.
func TestSubsamplerAgainstReference(t *testing.T) {
	c := tinyConfig(t, "")
	w := newWeights(c)
	mel := randomMel(c, 1)
	hidden, _, valid := encoderRef(t, c, w, mel, clip)
	s, err := NewSubsampler(c, rounded{w})
	if err != nil {
		t.Fatal(err)
	}
	mb := c.Enc.MelBins
	got := s.Run(f32(mel[:clip*mb]), clip)
	n, k, d := Tokens(clip), s.Width(), c.Enc.HiddenSize
	if n != valid || len(got) != n*k || k != c.Enc.SubChannels*mb/8 {
		t.Fatalf("%d values of %d positions of %d, want %d positions of %d", len(got), n, k, valid, c.Enc.SubChannels*mb/8)
	}
	ref := ref{t, w, c.Enc.RMSNormEps}
	x := make([]float64, len(got))
	for i, v := range got {
		x[i] = float64(v)
	}
	y := ref.linear(x, encPrefix+"pre_encode.out", k, d, true)
	if err := relErr(f32(y), hidden[0][:n*d]); err > 1e-5 {
		t.Errorf("relative error %g against the reference's input of block 0", err)
	}
}
