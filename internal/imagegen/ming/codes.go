package ming

import (
	"fmt"
	"io"
	"math"
	"time"

	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
	"github.com/shibukawa/bonsaiai/internal/palette"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// CodeIters are the passes of weighted Lloyd a table takes (flux3klein's).
const CodeIters = 20

// CodesDir is the folder of an export of the DiT's lut8 tables fitted to the activations.
const CodesDir = "codes"

// ditMatrices are the DiT's matrices the programs read in lutN (Weights' names): the refiners'
// and the layers'.
func ditMatrices(c mil.Dit) []string {
	var prefixes []string
	for i := range c.Refiners {
		prefixes = append(prefixes, fmt.Sprintf("dit.noise_refiner.%d.", i), fmt.Sprintf("dit.context_refiner.%d.", i))
	}
	for i := range c.Layers {
		prefixes = append(prefixes, fmt.Sprintf("dit.layers.%d.", i))
	}
	var out []string
	for _, p := range prefixes {
		for _, n := range []string{"attention.to_q.weight", "attention.to_k.weight", "attention.to_v.weight", "attention.to_out.0.weight",
			"feed_forward.w1.weight", "feed_forward.w3.weight", "feed_forward.w2.weight"} {
			out = append(out, p+n)
		}
	}
	return out
}

// FitCodes writes into out the lut8 tables of the DiT's matrices fitted against the activations,
// as FLUX.3 klein's (flux3klein.FitCodes): weighted Lloyd from the uniform levels
// (palette.QuantizeWeightedMinMax), each weight's error counted by the mean square of its
// layer's input at its column, from stats (NAME.x2 by in-feature for Weights' "dit." names:
// tools/ref/ref_ming_image.py dit --stats). The matrices are read through w as the programs read
// them (the rotary rows permuted). A matrix stats leaves out keeps the format's own fitting.
func FitCodes(w *mil.Weights, c mil.Dit, stats, out string, log io.Writer) error {
	st, err := safetensors.Open(stats)
	if err != nil {
		return err
	}
	defer st.Close()
	cw, err := palette.NewCodesWriter(out)
	if err != nil {
		return err
	}
	t0 := time.Now()
	n, skipped := 0, 0
	var se, sr float64
	for _, name := range ditMatrices(c) {
		if _, ok := st.Lookup(name + ".x2"); !ok {
			skipped++
			continue
		}
		x2, err := st.Float32(name + ".x2")
		if err != nil {
			return err
		}
		v, shape, err := w.Get(name)
		if err != nil {
			return err
		}
		rows, cols := shape[0], shape[1]
		if len(x2) != cols || rows%16 != 0 {
			return fmt.Errorf("ming: %s (%d x %d): %d mean squares", name, rows, cols, len(x2))
		}
		q := palette.QuantizeWeightedMinMax(v, rows, cols, 16, 0, 8, CodeIters, x2)
		if err := cw.Add(name, v, q); err != nil {
			return err
		}
		dq := q.Dequantize()
		for i, x := range v {
			d := float64(dq[i] - x)
			se += float64(x2[i%cols]) * d * d
			sr += float64(x2[i%cols]) * float64(x) * float64(x)
		}
		n++
	}
	if err := cw.Close(); err != nil {
		return err
	}
	if n == 0 {
		return fmt.Errorf("ming: %s holds the statistics of none of the DiT's matrices", stats)
	}
	fmt.Fprintf(log, "lut8 tables of %d matrices fitted to the activations (%d left to the format's), weighted relative error %.4f, %s\n",
		n, skipped, math.Sqrt(se/sr), time.Since(t0).Round(time.Second))
	return nil
}
