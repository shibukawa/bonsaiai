package flmdec

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// G4Assistant is Gemma 4's multi-token prediction drafter (transformers' Gemma4AssistantForCausalLM,
// google/gemma-4-E4B-it(-qat-q4_0-unquantized)-assistant) on the host: a Gemma 4 text model of 4
// layers, 256 wide, whose every layer reads the target's keys and values (the last sliding and
// full layers before its shared ones: G4's KV buffers) in place of its own. A step reads the
// target's scaled embedding of a token beside a hidden state (the target's final one, after its
// norm, for a round's first; its own after that), runs its layers at the position of the token
// (the target holds the positions before it), and gives a token (the best of the tokens of the
// centroid_intermediate_top_k best clusters, scored against its embedding table) and its next
// hidden state (post_projection, the target's width). As internal/chat's assistDrafter (Apple's).
type G4Assistant struct {
	D, BD, Layers  int // its width, the target's
	Heads, KVHeads int
	Inter          int
	local          []bool
	dh             []int
	window         int
	eps            float32
	inv            [2][]float64 // rope: sliding, full
	pre, post      []float32    // 256 x 2 BD, BD x 256
	ly             []g4aLayer
	norm           []float32
	centroids      []float32 // num_centroids x D
	order          []int32   // num_centroids x vocab/num_centroids
	embed          []byte    // vocab x D bf16 (its tied output)
	topK, perC     int
	f              *safetensors.File
}

type g4aLayer struct {
	q, o, gate, up, down []float32
	qn                   []float32
	n                    [4][]float32 // input, post attention, pre and post feedforward
	scale                float32
}

// LoadG4Assistant reads the drafter's release in dir (config.json, model.safetensors) for the
// target t.
func LoadG4Assistant(dir string, t *G4) (*G4Assistant, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var top struct {
		Model     string          `json:"model_type"`
		Backbone  int             `json:"backbone_hidden_size"`
		Centroids int             `json:"num_centroids"`
		TopK      int             `json:"centroid_intermediate_top_k"`
		Ordered   bool            `json:"use_ordered_embeddings"`
		Text      json.RawMessage `json:"text_config"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, err
	}
	if top.Model != "gemma4_assistant" || !top.Ordered {
		return nil, fmt.Errorf("flmdec: %s is not a Gemma 4 assistant with ordered embeddings", dir)
	}
	var tc G4Config
	if err := json.Unmarshal(top.Text, &tc); err != nil {
		return nil, err
	}
	if top.Backbone != t.S.D {
		return nil, fmt.Errorf("flmdec: the assistant's backbone is %d wide, the target %d", top.Backbone, t.S.D)
	}
	f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, err
	}
	if err := f.MapFile(); err != nil {
		return nil, err
	}
	a := &G4Assistant{D: tc.HiddenSize, BD: top.Backbone, Layers: tc.NumLayers, Heads: tc.NumHeads, KVHeads: t.S.KVHeads,
		Inter: tc.Intermediate, window: tc.SlidingWindow, eps: float32(tc.NormEps), topK: top.TopK, f: f}
	if a.eps == 0 {
		a.eps = 1e-6
	}
	a.inv[0], a.inv[1] = tc.InvFreq(true), tc.InvFreq(false)
	get := func(n string) []float32 {
		if err != nil {
			return nil
		}
		var v []float32
		v, err = f.Float32(n)
		return v
	}
	a.pre, a.post = get("pre_projection.weight"), get("post_projection.weight")
	a.norm = get("model.norm.weight")
	a.centroids = get("masked_embedding.centroids.weight")
	for i := 0; i < a.Layers; i++ {
		p := fmt.Sprintf("model.layers.%d.", i)
		var l g4aLayer
		l.q, l.o = get(p+"self_attn.q_proj.weight"), get(p+"self_attn.o_proj.weight")
		l.qn = get(p + "self_attn.q_norm.weight")
		l.gate, l.up, l.down = get(p+"mlp.gate_proj.weight"), get(p+"mlp.up_proj.weight"), get(p+"mlp.down_proj.weight")
		for j, n := range []string{"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"} {
			l.n[j] = get(p + n + ".weight")
		}
		if s := get(p + "layer_scalar"); len(s) > 0 {
			l.scale = s[0]
		}
		a.ly = append(a.ly, l)
		local := tc.LayerTypes[i] == "sliding_attention"
		a.local = append(a.local, local)
		dh := tc.GlobalHeadDim
		if local {
			dh = tc.HeadDim
		}
		a.dh = append(a.dh, dh)
	}
	if err != nil {
		return nil, err
	}
	if a.embed, err = f.Map("model.embed_tokens.weight"); err != nil {
		return nil, err
	}
	ob, err := f.Bytes("masked_embedding.token_ordering")
	if err != nil {
		return nil, err
	}
	a.order = make([]int32, len(ob)/8)
	for i := range a.order {
		a.order[i] = int32(binary.LittleEndian.Uint64(ob[8*i:]))
	}
	a.perC = len(a.order) / top.Centroids
	return a, nil
}

// Close releases the drafter's file.
func (a *G4Assistant) Close() { a.f.Close() }

func matVec(dst, w, x []float32, rows, cols int) {
	g4Parallel((rows+63)/64, func(c int) {
		for r := c * 64; r < min(rows, (c+1)*64); r++ {
			dst[r] = Dot(w[r*cols:(r+1)*cols], x)
		}
	})
}

// FinalHidden is the target's final norm of its last hidden state (the first step's h).
func (m *G4) FinalHidden() ([]float32, error) {
	D := m.S.D
	h := make([]float32, D)
	if err := m.readX(h); err != nil {
		return nil, err
	}
	nw, err := m.ck.F32("norm.weight")
	if err != nil {
		return nil, err
	}
	rms(h, h, nw, float32(m.C.NormEps))
	return h, nil
}

// kvRows makes the host's copy of the target's keys and values of layer li hold positions [0, n)
// (the rows the decode steps wrote since the last call read from the device).
func (m *G4) kvRows(li, n int) ([]uint16, error) {
	ly := m.lay[li]
	if m.kvSynced == nil {
		m.kvSynced = map[int]int{}
	}
	from := max(min(m.kvSynced[li], n), ly.l.Base)
	if n > from {
		l := ly.l
		if err := ly.kv.SyncFromDevice(2*l.KVOff(from, false), 2*(n-from)*l.KVRowStride()); err != nil {
			return nil, err
		}
	}
	m.kvSynced[li] = n
	return bf16s(ly.kv.Bytes()), nil
}

// Draft runs k steps of the assistant from tok, the token just picked at position pos (the target
// holds [0, pos)), with h the target's final hidden state after position pos - 1: the drafts.
func (a *G4Assistant) Draft(t *G4, tok int32, h []float32, pos, k int) ([]int32, error) {
	s := t.S
	src := [2]int{t.S.KVSource(s.Layers - s.Shared), -1} // the sliding source, the full one
	for i := s.Layers - s.Shared; i < s.Layers; i++ {
		if !s.IsLocal(i) {
			src[1] = s.KVSource(i)
			break
		}
	}
	if !s.IsLocal(src[0]) {
		src[0], src[1] = src[1], src[0]
	}
	var kv [2][]uint16
	for i, li := range src {
		var err error
		if kv[i], err = t.kvRows(li, pos); err != nil {
			return nil, err
		}
	}
	BD, D := a.BD, a.D
	x := make([]float32, 2*BD)
	cur := append([]float32(nil), h...)
	sc := float32(math.Sqrt(float64(BD)))
	var drafts []int32
	for step := 0; step < k; step++ {
		vecops.BF16ToF32(x[:BD], t.embed[int(tok)*2*BD:(int(tok)+1)*2*BD])
		for i := range x[:BD] {
			x[i] *= sc
		}
		copy(x[BD:], cur)
		hs := make([]float32, D)
		matVec(hs, a.pre, x, D, 2*BD)
		for li, l := range a.ly {
			kind := 1
			if a.local[li] {
				kind = 0
			}
			tl := t.lay[src[kind]].l
			a.layer(l, hs, kv[kind], tl, a.dh[li], pos, a.local[li])
		}
		rms(hs, hs, a.norm, a.eps)
		tok = a.pick(hs)
		drafts = append(drafts, tok)
		matVec(cur, a.post, hs, BD, D)
	}
	return drafts, nil
}

// layer is one decoder layer of the assistant on x (D), its attention over the target's keys and
// values kv (layer tl's rows) of the positions before pos (a sliding layer's last window).
func (a *G4Assistant) layer(l g4aLayer, x []float32, kv []uint16, tl G4Layer, dh, pos int, local bool) {
	D, H := a.D, a.Heads
	n := make([]float32, D)
	rms(n, x, l.n[0], a.eps)
	q := make([]float32, H*dh)
	matVec(q, l.q, n, H*dh, D)
	kind := 1
	if local {
		kind = 0
	}
	inv := a.inv[kind]
	half := dh / 2
	for h := 0; h < H; h++ {
		v := q[h*dh : (h+1)*dh]
		rms(v, v, l.qn, a.eps)
		for j := 0; j < half; j++ {
			sn, c := math.Sincos(inv[j] * float64(pos))
			p, r := v[j], v[j+half]
			v[j], v[j+half] = p*float32(c)-r*float32(sn), r*float32(c)+p*float32(sn)
		}
	}
	lo := 0
	if local {
		lo = max(0, pos-a.window)
	}
	o := make([]float32, H*dh)
	grp := H / a.KVHeads
	g4Parallel(H, func(h int) {
		kh := h / grp
		qq := q[h*dh : (h+1)*dh]
		sc := make([]float32, pos-lo)
		mx := float32(math.Inf(-1))
		krow := make([]float32, dh)
		for p := lo; p < pos; p++ {
			vecops.BF16ToF32(krow, u16bytes(kv[tl.KVOff(p, false)+kh*dh:][:dh]))
			s := Dot(qq, krow)
			sc[p-lo] = s
			mx = max(mx, s)
		}
		var z float32
		for i := range sc {
			sc[i] = float32(math.Exp(float64(sc[i] - mx)))
			z += sc[i]
		}
		out := o[h*dh : (h+1)*dh]
		for p := lo; p < pos; p++ {
			vecops.BF16ToF32(krow, u16bytes(kv[tl.KVOff(p, true)+kh*dh:][:dh]))
			w := sc[p-lo] / z
			for e := range out {
				out[e] += w * krow[e]
			}
		}
	})
	y := make([]float32, D)
	matVec(y, l.o, o, D, H*dh)
	rms(y, y, l.n[1], a.eps)
	for i := range x {
		x[i] += y[i]
	}
	rms(n, x, l.n[2], a.eps)
	g, u := make([]float32, a.Inter), make([]float32, a.Inter)
	matVec(g, l.gate, n, a.Inter, D)
	matVec(u, l.up, n, a.Inter, D)
	for i := range g {
		g[i] = geluTanh(g[i]) * u[i]
	}
	matVec(y, l.down, g, D, a.Inter)
	rms(y, y, l.n[3], a.eps)
	for i := range x {
		x[i] = (x[i] + y[i]) * l.scale
	}
}

// pick is the best token of the topK best clusters (Gemma4AssistantMaskedEmbedder).
func (a *G4Assistant) pick(hn []float32) int32 {
	nc := len(a.centroids) / a.D
	y := make([]float32, nc)
	matVec(y, a.centroids, hn, nc, a.D)
	idx := make([]int, nc)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool { return y[idx[i]] > y[idx[j]] })
	type best struct {
		t int32
		s float32
	}
	bs := make([]best, a.topK)
	g4Parallel(a.topK, func(ci int) {
		c := idx[ci]
		r := make([]float32, a.D)
		b := best{-1, float32(math.Inf(-1))}
		for _, t := range a.order[c*a.perC : (c+1)*a.perC] {
			vecops.BF16ToF32(r, a.embed[2*int(t)*a.D:2*(int(t)+1)*a.D])
			if s := Dot(hn, r); s > b.s {
				b = best{t, s}
			}
		}
		bs[ci] = b
	})
	b := bs[0]
	for _, x := range bs[1:] {
		if x.s > b.s {
			b = x
		}
	}
	return b.t
}

func u16bytes(v []uint16) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), 2*len(v)) }
