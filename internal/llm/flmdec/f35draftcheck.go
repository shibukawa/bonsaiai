package flmdec

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"strings"
)

// DrafterSelfCheck runs the drafter's device paths against the host (UseDrafter first): each kind of
// matrix product on random rows against the checkpoint's bf16 weights in float, and the context
// attention over random keys and values in the ring against the host's attention, at a few
// contexts. The report gives each the cosine and the relative error.
func (m *F35) DrafterSelfCheck(ctx context.Context) (string, error) {
	d := m.dr
	if d == nil {
		return "", fmt.Errorf("flmdec: no drafter")
	}
	if err := m.ver.cold.Run(ctx); err != nil {
		return "", err
	}
	var sb strings.Builder
	rng := rand.New(rand.NewSource(3))
	cmp := func(name string, got, want []float32) {
		var dot, gg, ww, e float64
		for i := range got {
			a, b := float64(got[i]), float64(want[i])
			dot += a * b
			gg += a * a
			ww += b * b
			e += (a - b) * (a - b)
		}
		fmt.Fprintf(&sb, "%-22s cos %.5f, rel err %.4f\n", name, dot/math.Sqrt(gg*ww+1e-30), math.Sqrt(e/(ww+1e-30)))
	}
	type part struct {
		name string
		rows int
	}
	host := func(parts []part, K int, X []float32, T int) ([]float32, int, error) {
		N := 0
		for _, p := range parts {
			N += p.rows
		}
		Y := make([]float32, T*N)
		r0 := 0
		for _, p := range parts {
			w, err := d.f.Float32(p.name)
			if err != nil {
				return nil, 0, err
			}
			parallel(p.rows, func(r int) {
				for t := 0; t < T; t++ {
					Y[t*N+r0+r] = Dot(w[r*K:(r+1)*K], X[t*K:(t+1)*K])
				}
			})
			r0 += p.rows
		}
		return Y, N, nil
	}
	for _, c := range []struct {
		name  string
		id    int
		parts []part
		T     int
	}{
		{"qkv l0 (1 slice)", d.id.qkv[0], []part{{"layers.0.self_attn.q_proj.weight", dfQD}, {"layers.0.self_attn.k_proj.weight", dfKVD}, {"layers.0.self_attn.v_proj.weight", dfKVD}}, 8},
		{"qkv l0 T=1", d.id.qkv[0], []part{{"layers.0.self_attn.q_proj.weight", dfQD}, {"layers.0.self_attn.k_proj.weight", dfKVD}, {"layers.0.self_attn.v_proj.weight", dfKVD}}, 1},
		{"o l2 (2 slices)", d.id.o[2], []part{{"layers.2.self_attn.o_proj.weight", dfD}}, 8},
		{"down l4 (4 slices)", d.id.down[4], []part{{"layers.4.mlp.down_proj.weight", dfD}}, 8},
		{"gate|up l1", d.id.gu[1], []part{{"layers.1.mlp.gate_proj.weight", dfFF}, {"layers.1.mlp.up_proj.weight", dfFF}}, 8},
		{"fc (8 slices)", d.id.fc, []part{{"fc.weight", dfD}}, 8},
		{"adyn l0 (bfp16)", d.id.adyn[0], []part{{"layers.0.attention_conv.kernel_projection.weight", 640}}, 8},
		{"mdyn l3 (bfp16) T=3", d.id.mdyn[3], []part{{"layers.3.mlp_conv.kernel_projection.weight", 640}}, 3},
	} {
		mx := d.g.m[c.id]
		X := make([]float32, c.T*mx.K)
		for i := range X {
			X[i] = float32(rng.NormFloat64())
		}
		want, N, err := host(c.parts, mx.K, X, c.T)
		if err != nil {
			return "", err
		}
		got := make([]float32, c.T*N)
		if err := d.mm(ctx, c.id, X, c.T, got, N); err != nil {
			return "", err
		}
		cmp(c.name, got, want)
	}
	// the vocabulary head against the embedding rows
	{
		X := make([]float32, 7*dfD)
		for i := range X {
			X[i] = float32(rng.NormFloat64())
		}
		NV := len(d.vids)
		got := make([]float32, 7*NV)
		if err := d.mm(ctx, d.id.voc, X, 7, got, NV); err != nil {
			return "", err
		}
		want := make([]float32, 7*NV)
		parallel(NV, func(i int) {
			row := bf16Floats(m.embed[int(d.vids[i])*2*dfD : (int(d.vids[i])+1)*2*dfD])
			for t := 0; t < 7; t++ {
				want[t*NV+i] = Dot(row, X[t*dfD:(t+1)*dfD])
			}
		})
		cmp("draft head", got, want)
	}
	// the ring attention: random keys and values at positions 0 .. 2600, queries at a few contexts
	// (d.base 0), against the host's softmax over the same keys (bf16-rounded the same way)
	d.restart(0)
	const P = 2600
	K := make([]float32, dfNL*P*dfKVD)
	V := make([]float32, dfNL*P*dfKVD)
	for i := range K {
		K[i] = float32(rng.NormFloat64())
		V[i] = float32(rng.NormFloat64())
	}
	for _, a := range []int{1, 255, 256, 1100, P} {
		// store positions up to a (the ring holds the last 2048)
		d.restart(0)
		from := max(0, a-dfARing)
		for p := from; p < a; p++ {
			for l := 0; l < dfNL; l++ {
				d.attnStore(l, p, K[(l*P+p)*dfKVD:][:dfKVD], V[(l*P+p)*dfKVD:][:dfKVD])
			}
		}
		if err := d.attnFlush(); err != nil {
			return "", err
		}
		d.base = from
		const T = 8
		Q := make([]float32, T*dfQD)
		for i := range Q {
			Q[i] = float32(rng.NormFloat64())
		}
		const qs = dfScale * 1.4426950408889634
		mm, ll, O := make([]float32, T*dfH), make([]float32, T*dfH), make([]float32, T*dfQD)
		l := 2
		if err := d.attnCtx(ctx, l, Q, T, qs, a, mm, ll, O); err != nil {
			return "", err
		}
		got := make([]float32, T*dfQD)
		want := make([]float32, T*dfQD)
		for t := 0; t < T; t++ {
			for h := 0; h < dfH; h++ {
				kv := h / 4
				o := got[t*dfQD+h*dfHD:][:dfHD]
				if ll[t*dfH+h] > 0 {
					for i := range o {
						o[i] = O[t*dfQD+h*dfHD+i] / ll[t*dfH+h]
					}
				}
				Lt := max(0, min(a-d.base, dfARing-1-t))
				if Lt == 0 {
					continue
				}
				qh := Q[t*dfQD+h*dfHD:][:dfHD]
				sc := make([]float64, Lt)
				mx := math.Inf(-1)
				for i := 0; i < Lt; i++ {
					p := a - Lt + i
					sc[i] = float64(Dot(qh, K[(l*P+p)*dfKVD+kv*dfHD:][:dfHD])) * dfScale
					mx = math.Max(mx, sc[i])
				}
				var sum float64
				for i := range sc {
					sc[i] = math.Exp(sc[i] - mx)
					sum += sc[i]
				}
				w := want[t*dfQD+h*dfHD:][:dfHD]
				for i := 0; i < Lt; i++ {
					p := a - Lt + i
					vv := V[(l*P+p)*dfKVD+kv*dfHD:][:dfHD]
					for c := range w {
						w[c] += float32(sc[i]/sum) * vv[c]
					}
				}
			}
		}
		cmp(fmt.Sprintf("attention at %d", a), got, want)
	}
	d.restart(0)
	m.forgetTaps(m.pos, true)
	return sb.String(), nil
}
