package flux3klein

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein/mil"
	"github.com/shibukawa/bonsaiai/internal/imagegen/hostmath"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// TimeFile is an export's file of the timesteps' embeddings and the modulations' weights (bf16, as
// the checkpoint holds them): the host computes them in float32, 14 rows a step that every block of
// a stream takes (they drifted on the Neural Engine in Sana: new-model-checklist 3.3).
const TimeFile = "time.safetensors"

// timeTensors are the weights of the host's part, in timeEmbed's order (none has a bias).
var timeTensors = []string{
	"dit.timestep_embedder.linear_1.weight",
	"dit.timestep_embedder.linear_2.weight",
	"dit.target_timestep_embedder.linear_1.weight",
	"dit.target_timestep_embedder.linear_2.weight",
	"dit.early_stream_modulations.txt.linear.weight",
	"dit.early_stream_modulations.image.linear.weight",
	"dit.single_stream_modulations.txt.linear.weight",
	"dit.single_stream_modulations.image.linear.weight",
	"dit.norm_out.linear.weight",
}

// timeEmbed is the timesteps' embeddings and the modulations on the host. The weights are the
// file's bf16 values, mapped where the system maps files and decoded as they are multiplied
// (hostmath.LinearBF16): 305 MB that were 610 MB of float32 for each picture.
type timeEmbed struct {
	E, In int
	w     [][]byte // bf16 rows, of f
	f     *safetensors.File
}

// close lets the file go.
func (e *timeEmbed) close() {
	e.w = nil
	e.f.Close()
}

func writeTimeFile(path string, w *mil.Weights) error {
	var outs []safetensors.Out
	for _, n := range timeTensors {
		if w.Has(n[:len(n)-len("weight")] + "bias") {
			return fmt.Errorf("flux3klein: %s has a bias, which the host's modulation leaves out", n)
		}
		v, shape, err := w.Get(n)
		if err != nil {
			return err
		}
		outs = append(outs, safetensors.Out{Name: n, DType: "BF16", Shape: shape, Size: int64(2 * len(v)), Data: hostmath.BF16Reader(v)})
	}
	return safetensors.Write(path, outs, nil)
}

func readTimeFile(path string, E, timeIn int) (*timeEmbed, error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, err
	}
	e := &timeEmbed{E: E, In: timeIn, f: f}
	outs := []int{E, E, E, E, 3 * E, 3 * E, 3 * E, 3 * E, 2 * E}
	for i, n := range timeTensors {
		t, ok := f.Lookup(n)
		if !ok || t.DType != "BF16" {
			e.close()
			return nil, fmt.Errorf("flux3klein: %s: no bf16 tensor %s", path, n)
		}
		v, err := f.Map(n)
		if err != nil {
			e.close()
			return nil, err
		}
		in := E
		if i == 0 || i == 2 {
			in = timeIn
		}
		if len(v) != 2*outs[i]*in {
			e.close()
			return nil, fmt.Errorf("flux3klein: %s: %s holds %d values for (%d, %d)", path, n, len(v)/2, outs[i], in)
		}
		e.w = append(e.w, v)
	}
	return e, nil
}

// embed is a timestep embedder's output (the time embedder's when target is false) at t, which the
// pipeline hands it in bf16 and multiplies by 1000 in bf16 (timestep.to(dtype) * 1000): the
// sinusoid, linear_1, SiLU, linear_2.
func (e *timeEmbed) embed(t float64, target bool) []float32 {
	i := 0
	if target {
		i = 2
	}
	ts := hostmath.RoundBF16(hostmath.RoundBF16(float32(t)) * 1000)
	return hostmath.LinearBF16(e.w[i+1], nil, hostmath.SiLU(hostmath.LinearBF16(e.w[i], nil, hostmath.Sinusoid(float64(ts), e.In))))
}

// modulation is the modulation rows of a step from sigma to next (mil.ModRows x hidden, in
// mil.ModTextEarly's order): the image's embedding is the time embedder's at sigma plus the target
// embedder's at next; the text's (and a reference's) the time embedder's at 0 plus the target's at
// next (Flux3Transformer2DModel.forward). Each modulation is a linear of its embedding's SiLU:
// shift, scale and gate rows, and norm_out's scale and shift.
func (e *timeEmbed) modulation(sigma, next float64) []float32 {
	tgt := e.embed(next, true)
	img, zero := e.embed(sigma, false), e.embed(0, false)
	for i := range img {
		img[i] += tgt[i]
		zero[i] += tgt[i]
	}
	ai, az := hostmath.SiLU(img), hostmath.SiLU(zero)
	var out []float32
	for i, a := range [][]float32{az, ai, az, ai, ai} {
		out = append(out, hostmath.LinearBF16(e.w[4+i], nil, a)...)
	}
	return out
}
