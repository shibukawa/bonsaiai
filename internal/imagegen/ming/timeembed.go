package ming

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
)

// timeEmbed is the DiT's weights the host runs a step's timestep through: t_embedder and every
// modulated block's adaLN_modulation (the noise refiner's, the layers', the final layer's), float32.
type timeEmbed struct {
	w0, b0, w2, b2 []float32 // t_embedder.mlp.0 (1024 x 256), .2 (256 x 1024)
	blocks         [][2][]float32
	fw, fb         []float32 // the final layer's adaLN_modulation.1 (hidden x 256)
}

const freqDim = 256

func readTimeEmbed(root string, c mil.Dit) (*timeEmbed, error) {
	w, err := mil.OpenWeights(root, c.HeadDim)
	if err != nil {
		return nil, err
	}
	defer w.Close()
	te := &timeEmbed{}
	get := func(name string) []float32 {
		if err != nil {
			return nil
		}
		var v []float32
		v, _, err = w.Get("dit." + name)
		return v
	}
	te.w0, te.b0 = get("t_embedder.mlp.0.weight"), get("t_embedder.mlp.0.bias")
	te.w2, te.b2 = get("t_embedder.mlp.2.weight"), get("t_embedder.mlp.2.bias")
	for i := range c.Refiners {
		te.blocks = append(te.blocks, [2][]float32{get(fmt.Sprintf("noise_refiner.%d.adaLN_modulation.0.weight", i)), get(fmt.Sprintf("noise_refiner.%d.adaLN_modulation.0.bias", i))})
	}
	for i := range c.Layers {
		te.blocks = append(te.blocks, [2][]float32{get(fmt.Sprintf("layers.%d.adaLN_modulation.0.weight", i)), get(fmt.Sprintf("layers.%d.adaLN_modulation.0.bias", i))})
	}
	te.fw, te.fb = get("all_final_layer.2-1.adaLN_modulation.1.weight"), get("all_final_layer.2-1.adaLN_modulation.1.bias")
	return te, err
}

// linear is w (out x in) times x plus b, in float64 sums.
func linear(w, b, x []float32) []float32 {
	in := len(x)
	out := make([]float32, len(w)/in)
	var wg sync.WaitGroup
	n := runtime.NumCPU()
	for k := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for o := k; o < len(out); o += n {
				s := float64(b[o])
				row := w[o*in : (o+1)*in]
				for i, v := range x {
					s += float64(row[i]) * float64(v)
				}
				out[o] = float32(s)
			}
		}()
	}
	wg.Wait()
	return out
}

// mods is a step's modulation rows at the model's time t (1 - sigma; times t_scale): every
// modulated block's 1 + scale_msa, tanh(gate_msa), 1 + scale_mlp, tanh(gate_mlp), then the final
// layer's 1 + scale, each hidden wide.
func (te *timeEmbed) mods(c mil.Dit, t float64) []float32 {
	t *= c.TScale
	half := freqDim / 2
	f := make([]float32, freqDim)
	for k := range half {
		// TimestepEmbedder.timestep_embedding in float32
		fr := float32(math.Exp(-math.Log(10000) * float64(k) / float64(half)))
		a := float64(float32(t) * fr)
		f[k], f[half+k] = float32(math.Cos(a)), float32(math.Sin(a))
	}
	h := linear(te.w0, te.b0, f)
	for i, v := range h {
		h[i] = v / (1 + float32(math.Exp(-float64(v))))
	}
	emb := linear(te.w2, te.b2, h)
	E := c.Hidden
	var out []float32
	for _, b := range te.blocks {
		m := linear(b[0], b[1], emb)
		for j := range E {
			m[j] += 1                                        // 1 + scale_msa
			m[E+j] = float32(math.Tanh(float64(m[E+j])))     // gate_msa
			m[2*E+j] += 1                                    // 1 + scale_mlp
			m[3*E+j] = float32(math.Tanh(float64(m[3*E+j]))) // gate_mlp
		}
		out = append(out, m...)
	}
	se := make([]float32, len(emb))
	for i, v := range emb {
		se[i] = v / (1 + float32(math.Exp(-float64(v))))
	}
	fm := linear(te.fw, te.fb, se)
	for j := range fm {
		fm[j] += 1
	}
	return append(out, fm...)
}
