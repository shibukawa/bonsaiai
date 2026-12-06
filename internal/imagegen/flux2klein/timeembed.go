package flux2klein

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein/mil"
	"github.com/shibukawa/bonsaiai/internal/imagegen/hostmath"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// TimeFile is an export's file of the timestep's embedding and the shared modulations' weights
// (bf16, as the checkpoint holds them): the host computes them in float32, 17 rows a step that
// every block takes (they drifted on the Neural Engine in Sana: new-model-checklist 3.3), 170 M
// multiply-adds.
const TimeFile = "time.safetensors"

// timeTensors are the time embedding's weights in the checkpoint ("dit."), in timeEmbed's order;
// their biases, when the checkpoint holds them, follow under the same names with .bias.
var timeTensors = []string{
	"dit.time_guidance_embed.timestep_embedder.linear_1.weight",
	"dit.time_guidance_embed.timestep_embedder.linear_2.weight",
	"dit.double_stream_modulation_img.linear.weight",
	"dit.double_stream_modulation_txt.linear.weight",
	"dit.single_stream_modulation.linear.weight",
	"dit.norm_out.linear.weight",
}

func biasOf(name string) string { return name[:len(name)-len("weight")] + "bias" }

// timeEmbed is the timestep's embedding and the modulations on the host. The weights are the
// file's bf16 values, mapped where the system maps files and decoded as they are multiplied
// (hostmath.LinearBF16: half the memory of their float32s); their biases (nil: none) float32.
type timeEmbed struct {
	E int
	w [][]byte // bf16 rows, of f
	b [][]float32
	f *safetensors.File // nil: w is not a file's (tests)
}

// close lets the file go.
func (e *timeEmbed) close() {
	e.w = nil
	if e.f != nil {
		e.f.Close()
	}
}

// writeTimeFile writes the time embedding's weights (and biases) to path as bf16.
func writeTimeFile(path string, w *mil.Weights) error {
	var outs []safetensors.Out
	for _, n := range timeTensors {
		for _, name := range []string{n, biasOf(n)} {
			if name != n && !w.Has(name) {
				continue
			}
			v, shape, err := w.Get(name)
			if err != nil {
				return err
			}
			outs = append(outs, safetensors.Out{Name: name, DType: "BF16", Shape: shape, Size: int64(2 * len(v)), Data: hostmath.BF16Reader(v)})
		}
	}
	return safetensors.Write(path, outs, nil)
}

func readTimeFile(path string, E, timeIn int) (*timeEmbed, error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, err
	}
	e := &timeEmbed{E: E, f: f}
	fail := func(err error) (*timeEmbed, error) {
		e.close()
		return nil, err
	}
	outs := []int{E, E, 6 * E, 6 * E, 3 * E, 2 * E}
	for i, n := range timeTensors {
		t, ok := f.Lookup(n)
		if !ok || t.DType != "BF16" {
			return fail(fmt.Errorf("flux2klein: %s: no bf16 tensor %s", path, n))
		}
		v, err := f.Map(n)
		if err != nil {
			return fail(err)
		}
		in := E
		if i == 0 {
			in = timeIn
		}
		if len(v) != 2*outs[i]*in {
			return fail(fmt.Errorf("flux2klein: %s: %s holds %d values for (%d, %d)", path, n, len(v)/2, outs[i], in))
		}
		var b []float32
		if _, ok := f.Lookup(biasOf(n)); ok {
			if b, err = f.Float32(biasOf(n)); err != nil {
				return fail(err)
			}
		}
		e.w, e.b = append(e.w, v), append(e.b, b)
	}
	return e, nil
}

// modulation is the modulation rows at sigma (mil.ModRows x hidden, in mil.ModImage's order): the
// timestep's embedding (linear_2 of the SiLU of linear_1 of the sinusoid of 1000 sigma), and each
// modulation's linear of its SiLU.
func (e *timeEmbed) modulation(sigma float64) []float32 {
	lin := hostmath.LinearBF16
	temb := lin(e.w[1], e.b[1], hostmath.SiLU(lin(e.w[0], e.b[0], hostmath.Sinusoid(1000*sigma, len(e.w[0])/2/e.E))))
	a := hostmath.SiLU(temb)
	var out []float32
	for i := 2; i < len(e.w); i++ {
		out = append(out, lin(e.w[i], e.b[i], a)...)
	}
	return out
}
