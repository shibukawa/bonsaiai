package flmdec

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/llm/deltarule"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
)

// matvec writes y = W x (W rows x len(x), row-major), its rows over the CPUs.
func matvec(y, W, x []float32) {
	K := len(x)
	n := len(y)
	workers := runtime.NumCPU()
	per := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		lo, hi := w*per, min(n, (w+1)*per)
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := lo; r < hi; r++ {
				y[r] = Dot(W[r*K:(r+1)*K], x)
			}
		}()
	}
	wg.Wait()
}

// pleHost is the n-gram embedding's block before its layer's mixer (ref_qwen4's ple): its key and
// value of the token's table rows, gated per stream by the key's match with the streams, then a
// dilated causal convolution of the gated values normed.
type pleHost struct {
	key, val              []float32 // N D x E, D x E
	normKey, normQ, normC []float32
	conv                  []float32 // channels x K
	K, dil                int
}

func newPLE(ck *Checkpoint, c *qwen4.Config) (*pleHost, error) {
	p := fmt.Sprintf("layers.%d.ple.", c.PLELayerIDs[0]-1)
	h := &pleHost{K: c.PLEConvKernel, dil: c.NGramSize}
	var err error
	if h.key, err = ck.F32(p + "key_proj.weight"); err != nil {
		return nil, err
	}
	if h.val, err = ck.F32(p + "value_proj.weight"); err != nil {
		return nil, err
	}
	for _, x := range []struct {
		dst  *[]float32
		name string
	}{{&h.normKey, "norm_key.weight"}, {&h.normQ, "norm_query.weight"}, {&h.normC, "norm_conv.weight"}} {
		if *x.dst, err = onePlus(ck, p+x.name); err != nil {
			return nil, err
		}
	}
	if h.conv, err = ck.F32(p + "conv1d.weight"); err != nil {
		return nil, err
	}
	return h, nil
}

// keyValue is the block's key (N D, normed) and value (D) of the token whose table rows are e.
func (h *pleHost) keyValue(e []float32, N int, eps float32) (key, val []float32) {
	ND := len(h.normKey)
	key = make([]float32, ND)
	matvec(key, h.key, e)
	groupRMS(key, key, h.normKey, N, eps)
	val = make([]float32, ND/N)
	matvec(val, h.val, e)
	return
}

// apply adds the block to the streams res (N of D) for the token's key and value (keyValue), its
// convolution's window from st at pos.
func (h *pleHost) apply(res, key, val []float32, N int, eps float32, st State, pos int) error {
	ND := len(res)
	D := ND / N
	q := make([]float32, ND)
	groupRMS(q, res, h.normQ, N, eps)
	gv := make([]float32, ND)
	for s := 0; s < N; s++ {
		v := float64(dot(key[s*D:(s+1)*D], q[s*D:(s+1)*D])) / math.Sqrt(float64(D))
		sg := math.Sqrt(math.Max(math.Abs(v), 1e-6))
		if v < 0 {
			sg = -sg
		}
		g := float32(1 / (1 + math.Exp(-sg)))
		for j := 0; j < D; j++ {
			gv[s*D+j] = g * val[j]
		}
	}
	normed := make([]float32, ND)
	groupRMS(normed, gv, h.normC, N, eps)
	win, err := st.PLEWindow(normed, pos)
	if err != nil {
		return err
	}
	T := len(win) / ND
	for ch := 0; ch < ND; ch++ {
		var acc float32
		for j := 0; j < h.K; j++ {
			back := (h.K - 1 - j) * h.dil
			acc += h.conv[ch*h.K+j] * win[(T-1-back)*ND+ch]
		}
		res[ch] += gv[ch] + silu(acc)
	}
	return nil
}

// gdnHost is a Gated DeltaNet layer's host part of a decode step: the short convolution of the
// projected q, k, v, the recurrence (deltarule.Block on the state's blocks) and the gated norm
// (its weight is in out_proj). The projection's row is qkv | z | a | b (Layout.InG's stacking).
type gdnHost struct {
	HK, HV, dk, dv, K int
	conv              []float32 // qkv channels x K
	A, dt             []float32 // -exp(A_log), dt_bias
	eps               float32
	hist              [][]float32 // the qkv rows before (K - 1), the latest last
	S                 []float32   // [HV][dv/16][dk][16]
}

func newGDNHost(ck *Checkpoint, c *qwen4.Config, p string) (*gdnHost, error) {
	g := &gdnHost{HK: c.LinearKeyHeads, HV: c.LinearValueHeads, dk: c.LinearKeyDim, dv: c.LinearValueDim, K: c.ConvKernel,
		eps: float32(c.NormEps)}
	var err error
	if g.conv, err = ck.F32(p + "conv1d.weight"); err != nil {
		return nil, err
	}
	alog, err := ck.F32(p + "A_log")
	if err != nil {
		return nil, err
	}
	g.A = make([]float32, len(alog))
	for i, a := range alog {
		g.A[i] = -float32(math.Exp(float64(a)))
	}
	if g.dt, err = ck.F32(p + "dt_bias"); err != nil {
		return nil, err
	}
	g.S = make([]float32, g.HV*g.dk*g.dv)
	return g, nil
}

func (g *gdnHost) reset() {
	g.hist = g.hist[:0]
	clear(g.S)
}

// step is the layer's output before out_proj (HV dv) for the projection's row y.
func (g *gdnHost) step(y []float32) []float32 {
	qk := g.HK * g.dk
	nqkv := 2*qk + g.HV*g.dv
	x := append([]float32(nil), y[:nqkv]...)
	z := y[nqkv : nqkv+g.HV*g.dv]
	a := y[nqkv+g.HV*g.dv : nqkv+g.HV*g.dv+g.HV]
	b := y[nqkv+g.HV*g.dv+g.HV : nqkv+g.HV*g.dv+2*g.HV]
	u := make([]float32, nqkv)
	t := len(g.hist)
	for ch := 0; ch < nqkv; ch++ {
		acc := g.conv[ch*g.K+g.K-1] * x[ch]
		for j := 0; j < g.K-1; j++ {
			back := g.K - 1 - j
			if back <= t {
				acc += g.conv[ch*g.K+j] * g.hist[t-back][ch]
			}
		}
		u[ch] = silu(acc)
	}
	g.hist = append(g.hist, x)
	if len(g.hist) > g.K-1 {
		g.hist = g.hist[len(g.hist)-(g.K-1):]
	}
	norm := func(v []float32, scale float64) {
		var ss float64
		for _, e := range v {
			ss += float64(e) * float64(e)
		}
		r := float32(1 / math.Sqrt(ss+1e-6) * scale)
		for i := range v {
			v[i] *= r
		}
	}
	q, k, v := u[:qk], u[qk:2*qk], u[2*qk:]
	for h := 0; h < g.HK; h++ {
		norm(q[h*g.dk:(h+1)*g.dk], 1/math.Sqrt(float64(g.dk)))
		norm(k[h*g.dk:(h+1)*g.dk], 1)
	}
	rep := g.HV / g.HK
	o := make([]float32, g.HV*g.dv)
	S := g.dv / deltarule.Slice
	var wg sync.WaitGroup
	for h := 0; h < g.HV; h++ {
		wg.Add(1)
		go func(h int) {
			defer wg.Done()
			kh := h / rep
			sp := float64(a[h] + g.dt[h])
			if sp < 20 {
				sp = math.Log1p(math.Exp(sp))
			}
			decay := float32(math.Exp(float64(g.A[h]) * sp))
			beta := sigmoid(b[h])
			kv, qv := k[kh*g.dk:(kh+1)*g.dk], q[kh*g.dk:(kh+1)*g.dk]
			for s := 0; s < S; s++ {
				blk := g.S[((h*S)+s)*g.dk*deltarule.Slice:][:g.dk*deltarule.Slice]
				deltarule.Block(blk, kv, qv, v[h*g.dv+s*deltarule.Slice:], decay, beta, o[h*g.dv+s*deltarule.Slice:])
			}
			oh := o[h*g.dv : (h+1)*g.dv]
			var ss float64
			for _, e := range oh {
				ss += float64(e) * float64(e)
			}
			r := float32(1 / math.Sqrt(ss/float64(g.dv)+float64(g.eps)))
			for i := range oh {
				oh[i] *= r * sigmoid(z[h*g.dv+i])
			}
		}(h)
	}
	wg.Wait()
	return o
}

// attnHost is a full attention layer's host part of a decode step: q and k normed (1 + w) and
// rotated (partial RoPE, the first rot dimensions); the attention is the State's, times
// sigmoid(gate). The projection's row is q_proj's (each head's q then its gate) | k | v | the
// indexer's queries | its key.
type attnHost struct {
	H, G, hd, rot int
	qn, kn        []float32
	inv           []float64
	eps           float32
}

func newAttnHost(ck *Checkpoint, c *qwen4.Config, p string) (*attnHost, error) {
	a := &attnHost{H: c.NumHeads, G: c.NumKVHeads, hd: c.HeadDim, rot: c.RotaryDim(), eps: float32(c.NormEps)}
	var err error
	if a.qn, err = onePlus(ck, p+"q_norm.weight"); err != nil {
		return nil, err
	}
	if a.kn, err = onePlus(ck, p+"k_norm.weight"); err != nil {
		return nil, err
	}
	for i := 0; i < a.rot/2; i++ {
		a.inv = append(a.inv, 1/math.Pow(c.RopeParameters.Theta, float64(2*i)/float64(a.rot)))
	}
	return a, nil
}

func (a *attnHost) norm(v, w []float32) {
	var ss float64
	for _, e := range v {
		ss += float64(e) * float64(e)
	}
	r := float32(1 / math.Sqrt(ss/float64(len(v))+float64(a.eps)))
	for i := range v {
		v[i] *= r * w[i]
	}
}

func (a *attnHost) rope(v []float32, pos int) {
	half := a.rot / 2
	for i := 0; i < half; i++ {
		ang := float64(pos) * a.inv[i]
		c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
		x0, x1 := v[i], v[i+half]
		v[i], v[i+half] = x0*c-x1*s, x1*c+x0*s
	}
}

// split is the projection's row y at pos as the attention reads it: q and k normed and rotated,
// v, the gate, the indexer's queries and key.
func (a *attnHost) split(y []float32, pos, iqn, ikn int) (q, k, v, gate, iq, ik []float32) {
	H, G, hd := a.H, a.G, a.hd
	q = make([]float32, H*hd)
	gate = make([]float32, H*hd)
	for h := 0; h < H; h++ {
		copy(q[h*hd:(h+1)*hd], y[h*2*hd:h*2*hd+hd])
		copy(gate[h*hd:(h+1)*hd], y[h*2*hd+hd:(h+1)*2*hd])
		a.norm(q[h*hd:(h+1)*hd], a.qn)
		a.rope(q[h*hd:(h+1)*hd], pos)
	}
	o := 2 * H * hd
	k = append([]float32(nil), y[o:o+G*hd]...)
	v = append([]float32(nil), y[o+G*hd:o+2*G*hd]...)
	for g := 0; g < G; g++ {
		a.norm(k[g*hd:(g+1)*hd], a.kn)
		a.rope(k[g*hd:(g+1)*hd], pos)
	}
	o += 2 * G * hd
	iq = y[o : o+iqn]
	ik = y[o+iqn : o+iqn+ikn]
	return
}

// splitInto is split into the caller's arrays, the positions' rotation computed once for the row
// (every head's is the same).
func (a *attnHost) splitInto(y []float32, pos int, q, k, v, gate, iq, ik []float32) {
	H, G, hd := a.H, a.G, a.hd
	half := a.rot / 2
	var cs, sn [64]float32
	for i := 0; i < half; i++ {
		s, c := math.Sincos(float64(pos) * a.inv[i])
		cs[i], sn[i] = float32(c), float32(s)
	}
	rope := func(x []float32) {
		for i := 0; i < half; i++ {
			x0, x1 := x[i], x[i+half]
			x[i], x[i+half] = x0*cs[i]-x1*sn[i], x1*cs[i]+x0*sn[i]
		}
	}
	norm := func(dst, src, w []float32) {
		r := float32(1 / math.Sqrt(float64(Dot(src, src))/float64(len(src))+float64(a.eps)))
		mulScale(dst, src, w, r)
	}
	for h := 0; h < H; h++ {
		norm(q[h*hd:(h+1)*hd], y[h*2*hd:h*2*hd+hd], a.qn)
		rope(q[h*hd : (h+1)*hd])
		copy(gate[h*hd:(h+1)*hd], y[h*2*hd+hd:(h+1)*2*hd])
	}
	o := 2 * H * hd
	for g := 0; g < G; g++ {
		norm(k[g*hd:(g+1)*hd], y[o+g*hd:o+(g+1)*hd], a.kn)
		rope(k[g*hd : (g+1)*hd])
	}
	copy(v, y[o+G*hd:o+2*G*hd])
	o += 2 * G * hd
	copy(iq, y[o:o+len(iq)])
	copy(ik, y[o+len(iq):o+len(iq)+len(ik)])
}

// denseAttend is each head's attention of q over the keys and values (the latest last).
func denseAttend(q []float32, keys, vals [][]float32, H, G, hd int) []float32 {
	o := make([]float32, H*hd)
	scale := float32(1 / math.Sqrt(float64(hd)))
	var wg sync.WaitGroup
	for h := 0; h < H; h++ {
		wg.Add(1)
		go func(h int) {
			defer wg.Done()
			g := h / (H / G)
			qh := q[h*hd : (h+1)*hd]
			sc := make([]float32, len(keys))
			mx := float32(math.Inf(-1))
			for t, kt := range keys {
				sc[t] = dot(qh, kt[g*hd:(g+1)*hd]) * scale
				mx = max(mx, sc[t])
			}
			var sum float32
			for t := range sc {
				sc[t] = float32(math.Exp(float64(sc[t] - mx)))
				sum += sc[t]
			}
			oh := o[h*hd : (h+1)*hd]
			for t, vt := range vals {
				p := sc[t] / sum
				for i := range oh {
					oh[i] += p * vt[g*hd+i]
				}
			}
		}(h)
	}
	wg.Wait()
	return o
}
