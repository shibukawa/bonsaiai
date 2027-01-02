package flmdec

import (
	"math"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/llm/nemotronh"
)

// nhMamba is a Mamba-2 mixer's host part and its state: the causal depthwise convolution over xBC
// (its window of the last ConvK-1 rows), silu; the scan of each head (head h reads B and C of group
// h / (heads / groups)); D x added; y silu(z), RMS-normed in groups (norm_before_gate false).
type nhMamba struct {
	c           *nemotronh.Config
	conv, convB []float32 // [ConvDim][ConvK], [ConvDim]
	A, D, dtB   []float32 // a head's: A = -exp(A_log) (llama.cpp's ssm_a), D, dt's bias
	norm        []float32 // [Inner]
	win         []float32 // [ConvK-1][ConvDim], the oldest first
	S           []float32 // [heads][head dim][states]
	xc, y, g    []float32
	eps         float32
}

func newNHMamba(c *nemotronh.Config, w NHWeights, i int) (*nhMamba, error) {
	m := &nhMamba{c: c, eps: float32(c.NormEps)}
	for _, t := range []struct {
		dst  *[]float32
		name string
	}{{&m.conv, "ssm_conv1d.weight"}, {&m.convB, "ssm_conv1d.bias"}, {&m.A, "ssm_a"}, {&m.D, "ssm_d"}, {&m.dtB, "ssm_dt.bias"}, {&m.norm, "ssm_norm.weight"}} {
		v, err := w.F32(nhName(i, t.name))
		if err != nil {
			return nil, err
		}
		*t.dst = v
	}
	m.win = make([]float32, (c.ConvKernel-1)*NHConvDim(c))
	m.S = make([]float32, c.MambaHeads*c.MambaHeadDim*c.StateSize)
	m.xc, m.y = make([]float32, NHConvDim(c)), make([]float32, NHInner(c))
	return m, nil
}

func (m *nhMamba) reset() {
	clear(m.win)
	clear(m.S)
}

func softplus(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

// step runs one token: in is in_proj's row (z, xBC, dt); the normed, gated y (Inner) for out_proj.
func (m *nhMamba) step(in []float32) []float32 {
	c := m.c
	inner, cd, K := NHInner(c), NHConvDim(c), c.ConvKernel
	z, xbc, dt := in[:inner], in[inner:inner+cd], in[inner+cd:inner+cd+c.MambaHeads]
	for ch := 0; ch < cd; ch++ {
		w := m.conv[ch*K : ch*K+K]
		v := m.convB[ch] + w[K-1]*xbc[ch]
		for k := 0; k < K-1; k++ {
			v += w[k] * m.win[k*cd+ch]
		}
		m.xc[ch] = v
	}
	f32.SiLU(m.xc, m.xc)
	copy(m.win, m.win[cd:])
	copy(m.win[(K-2)*cd:], xbc)
	H, P, N := c.MambaHeads, c.MambaHeadDim, c.StateSize
	per := H / c.NGroups
	x := m.xc[:inner]
	B, C := m.xc[inner:inner+c.NGroups*N], m.xc[inner+c.NGroups*N:]
	parallelN(H, 8, func(h int) {
		g := h / per
		d := softplus(dt[h] + m.dtB[h])
		dA := float32(math.Exp(float64(d * m.A[h])))
		Bg, Cg := B[g*N:(g+1)*N], C[g*N:(g+1)*N]
		for p := 0; p < P; p++ {
			xv := x[h*P+p]
			S := m.S[(h*P+p)*N : (h*P+p+1)*N]
			m.y[h*P+p] = scanRow(S, Bg, Cg, dA, d*xv) + m.D[h]*xv
		}
	})
	if len(m.g) != inner {
		m.g = make([]float32, inner)
	}
	f32.SiLU(m.g, z)
	for j := range m.y {
		m.y[j] *= m.g[j]
	}
	gs := inner / c.NGroups
	for g := 0; g < c.NGroups; g++ {
		nhRMSNorm(m.y[g*gs:(g+1)*gs], m.y[g*gs:(g+1)*gs], m.norm[g*gs:(g+1)*gs], m.eps)
	}
	return m.y
}

// nhRMSNorm writes x / rms(x) w into dst.
func nhRMSNorm(dst, x, w []float32, eps float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	r := float32(1 / math.Sqrt(ss/float64(len(x))+float64(eps)))
	for j, v := range x {
		dst[j] = v * r * w[j]
	}
}

// parallelN runs f(i) for i in [0, n) on up to w goroutines.
func parallelN(n, w int, f func(i int)) {
	w = min(w, n)
	var wg sync.WaitGroup
	for k := 0; k < w; k++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := k; i < n; i += w {
				f(i)
			}
		}()
	}
	wg.Wait()
}

// nhAttn is an attention layer's cache (float32 rows a position: the kv heads' keys, values).
type nhAttn struct {
	c    *nemotronh.Config
	k, v []float32
	n    int
}

func (a *nhAttn) reset() { a.n = 0; a.k = a.k[:0]; a.v = a.v[:0] }

// step appends the position's key and value (qkv's row: q, k, v) and attends: o (heads x dim).
func (a *nhAttn) step(qkv []float32, pos int) []float32 {
	c := a.c
	H, G, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
	kvw := G * hd
	q := qkv[:H*hd]
	a.k = append(a.k[:pos*kvw], qkv[H*hd:H*hd+kvw]...)
	a.v = append(a.v[:pos*kvw], qkv[H*hd+kvw:H*hd+2*kvw]...)
	a.n = pos + 1
	return a.attend(q, a.n)
}

// attend is a row's attention (q: heads x dim) over the first n positions: the keys split among
// workers, each its part's softmax (its own maximum and sum) and weighted values, merged.
func (a *nhAttn) attend(q []float32, n int) []float32 {
	c := a.c
	H, G, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
	kvw, per := G*hd, H/G
	scale := float32(1 / math.Sqrt(float64(hd)))
	W := min(20, (n+127)/128)
	chunk := (n + W - 1) / W
	type part struct {
		mx, sum []float32
		o       []float32
	}
	parts := make([]part, W)
	parallelN(W, W, func(w int) {
		j0, j1 := w*chunk, min(n, (w+1)*chunk)
		p := part{mx: make([]float32, H), sum: make([]float32, H), o: make([]float32, H*hd)}
		if j0 >= j1 {
			for h := range p.mx {
				p.mx[h] = float32(math.Inf(-1))
			}
			parts[w] = p
			return
		}
		s := make([]float32, j1-j0)
		for h := 0; h < H; h++ {
			g := h / per
			qh := q[h*hd : (h+1)*hd]
			mx := float32(math.Inf(-1))
			for j := j0; j < j1; j++ {
				v := Dot(qh, a.k[j*kvw+g*hd:j*kvw+(g+1)*hd]) * scale
				s[j-j0] = v
				mx = max(mx, v)
			}
			for j := range s {
				s[j] -= mx
			}
			f32.Exp(s, s)
			var sum float32
			oh := p.o[h*hd : (h+1)*hd]
			for j := j0; j < j1; j++ {
				sum += s[j-j0]
				f32.Axpy(oh, s[j-j0], a.v[j*kvw+g*hd:j*kvw+(g+1)*hd])
			}
			p.mx[h], p.sum[h] = mx, sum
		}
		parts[w] = p
	})
	o := make([]float32, H*hd)
	for h := 0; h < H; h++ {
		mx := float32(math.Inf(-1))
		for _, p := range parts {
			mx = max(mx, p.mx[h])
		}
		var sum float32
		oh := o[h*hd : (h+1)*hd]
		for _, p := range parts {
			if p.sum[h] == 0 {
				continue
			}
			f := float32(math.Exp(float64(p.mx[h] - mx)))
			sum += f * p.sum[h]
			f32.Axpy(oh, f, p.o[h*hd:(h+1)*hd])
		}
		for d := range oh {
			oh[d] /= sum
		}
	}
	return o
}

// nhRouter is a mixture's router: the experts by the sigmoid of their logits plus the bias, top k,
// their scores normed to sum 1 times the scale.
type nhRouter struct {
	W, bias []float32 // [experts][D], [experts]
	Wt      []float32 // W transposed ([D][experts]: a prompt's rows' product)
	k       int
	scale   float32
}

func (r *nhRouter) route(xn []float32) (ids []int, w []float32) {
	E := len(r.bias)
	D := len(r.W) / E
	lg := make([]float32, E)
	for e := 0; e < E; e++ {
		lg[e] = Dot(r.W[e*D:(e+1)*D], xn[:D])
	}
	return r.pick(lg)
}

// pick is the router's choice from the logits.
func (r *nhRouter) pick(lg []float32) (ids []int, w []float32) {
	E := len(r.bias)
	s := make([]float32, E)
	for e := range s {
		s[e] = sigmoid(lg[e])
	}
	// the top k by score plus bias, ties to the lower index (a stable sort's order)
	ids = make([]int, r.k)
	var used [4]uint64
	for j := range ids {
		best := -1
		var bv float32
		for e := 0; e < E; e++ {
			if used[e>>6]>>(e&63)&1 == 0 {
				if v := s[e] + r.bias[e]; best < 0 || v > bv {
					best, bv = e, v
				}
			}
		}
		ids[j] = best
		used[best>>6] |= 1 << (best & 63)
	}
	w = make([]float32, r.k)
	var sum float32
	for j, e := range ids {
		w[j] = s[e]
		sum += s[e]
	}
	for j := range w {
		w[j] *= r.scale / sum
	}
	return ids, w
}

func relu2(dst, x []float32) {
	dst = dst[:len(x)]
	for j, v := range x {
		v = max(v, 0)
		dst[j] = v * v
	}
}
