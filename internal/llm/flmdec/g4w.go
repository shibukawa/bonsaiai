package flmdec

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// The device images of FastFlowLM's Gemma 4 decode layer and LM head (g4seq.go), written from a
// release's checkpoint as the dev kit's host code loads its q4nx model (decoding/host/
// decoding_layer.cpp load_weights, lm_head_npu_bin/host/host.cpp): the projections in q4nx's
// Q4_1 (fused_prefill/host/cpu_q4_1.hpp: a row's 32 columns as ggml's q4_1, w = q d + m, d and m
// bf16; a chunk of 32 rows x 256 columns 5120 bytes: the scales and the minimums group major, then
// the codes in two planes of 16 rows, column major), chunks of a row block's in turn then
// interleaved by reorder_cpy; the per-layer input's three matrices in bf16 as [row block][k][32]
// (verify_decoding/tools/ple8_ref.py).

// g4Q41 is a Q4_1 chunk's bytes (32 rows x 256 columns).
const g4Q41 = 5120

// packQ41 writes w (rows x cols, row major; rows a multiple of 32, cols of 256) as Q4_1 chunks,
// row block major, each row's 32 columns' step, minimum and codes chosen by fit (q41MinMax,
// FastFlowLM's q4_1_quantize_pack, or q41Fit).
func packQ41(dst []byte, w []float32, rows, cols int, fit q41Fitter) {
	cb := cols / 256
	g4Parallel(rows/32, func(br int) {
		var q [32]byte
		for bc := 0; bc < cb; bc++ {
			blk := dst[(br*cb+bc)*g4Q41:][:g4Q41]
			clear(blk[1024:])
			for r := 0; r < 32; r++ {
				src := w[(br*32+r)*cols+bc*256:][:256]
				plane, sub := r/16, r%16
				base := 1024 + plane*2048 + sub/2
				shift := uint(sub%2) * 4
				for g := 0; g < 8; g++ {
					d16, m16 := fit(src[g*32:g*32+32], &q)
					binary.LittleEndian.PutUint16(blk[2*(g*32+r):], d16)
					binary.LittleEndian.PutUint16(blk[512+2*(g*32+r):], m16)
					for t := 0; t < 32; t++ {
						blk[base+(g*32+t)*8] |= q[t] << shift
					}
				}
			}
		}
	})
}

// q41Fitter chooses a group's step and minimum (bf16) and its 32 codes.
type q41Fitter func(x []float32, q *[32]byte) (d16, m16 uint16)

// q41MinMax is q4_1_quantize_pack's: d = (max - min) / 15 and m = min, both rounded to bf16, q =
// rint((x - m) / d) in [0, 15].
func q41MinMax(x []float32, q *[32]byte) (uint16, uint16) {
	lo, hi := x[0], x[0]
	for _, v := range x[1:] {
		lo, hi = min(lo, v), max(hi, v)
	}
	d16, m16 := bf16((hi-lo)/15), bf16(lo)
	q41Codes(x, bf16f(d16), bf16f(m16), q)
	return d16, m16
}

func q41Codes(x []float32, d, m float32, q *[32]byte) {
	inv := float32(0)
	if d > 0 {
		inv = 1 / d
	}
	for t, v := range x {
		q[t] = byte(max(0, min(15, int(math.RoundToEven(float64((v-m)*inv))))))
	}
}

// q41Err is the squared error of the values the kernel rebuilds (bf16Floor(q d + m)).
func q41Err(x []float32, d, m float32, q *[32]byte) float64 {
	var e float64
	for t, v := range x {
		r := bf16Floor(float32(math.FMA(float64(q[t]), float64(d), float64(m))))
		e += float64(v-r) * float64(v-r)
	}
	return e
}

// q41Fit is the least error of several fits of a group: min/max, the symmetric grid of ggml's
// q4_0 (d = the value of the largest magnitude / -8, m = -8 d: a quantization-aware trained
// checkpoint's weights lie on it), and each refined by least squares (the codes fixed, d and m
// the regression of x on them, rounded to bf16, the codes chosen again), the errors measured on
// the values the kernel rebuilds.
func q41Fit(x []float32, q *[32]byte) (uint16, uint16) {
	var bestD, bestM uint16
	best := math.Inf(1)
	var c [32]byte
	try := func(d16, m16 uint16) {
		d, m := bf16f(d16), bf16f(m16)
		q41Codes(x, d, m, &c)
		for it := 0; ; it++ {
			if e := q41Err(x, d, m, &c); e < best {
				best, bestD, bestM, *q = e, d16, m16, c
			}
			if it == 3 {
				return
			}
			// least squares of x = d c + m
			var sq, sqq, sx, sqx float64
			for t, v := range x {
				k := float64(c[t])
				sq, sqq, sx, sqx = sq+k, sqq+k*k, sx+float64(v), sqx+k*float64(v)
			}
			n := float64(len(x))
			den := n*sqq - sq*sq
			if den == 0 {
				return
			}
			nd := (n*sqx - sq*sx) / den
			nm := (sx - nd*sq) / n
			if nd <= 0 {
				return
			}
			d16, m16 = bf16(float32(nd)), bf16(float32(nm))
			d, m = bf16f(d16), bf16f(m16)
			q41Codes(x, d, m, &c)
		}
	}
	lo, hi := x[0], x[0]
	amax := x[0]
	for _, v := range x[1:] {
		lo, hi = min(lo, v), max(hi, v)
		if abs32(v) > abs32(amax) {
			amax = v
		}
	}
	try(bf16((hi-lo)/15), bf16(lo))
	if amax != 0 {
		d := bf16(abs32(amax / 8))
		try(d, bf16(-8*bf16f(d)))
		d = bf16(amax / -8)
		if bf16f(d) > 0 {
			try(d, bf16(-8*bf16f(d)))
		}
		d = bf16(abs32(amax) / 7)
		try(d, bf16(-8*bf16f(d)))
	}
	return bestD, bestM
}

func abs32(v float32) float32 { return float32(math.Abs(float64(v))) }

func bf16f(u uint16) float32 { return math.Float32frombits(uint32(u) << 16) }

// unpackQ41 is q4_1_unpack: the values the kernel rebuilds (bf16, the product's floor).
func unpackQ41(dst []float32, src []byte, rows, cols int) {
	cb := cols / 256
	for br := 0; br < rows/32; br++ {
		for bc := 0; bc < cb; bc++ {
			blk := src[(br*cb+bc)*g4Q41:]
			for r := 0; r < 32; r++ {
				plane, sub := r/16, r%16
				base := 1024 + plane*2048 + sub/2
				shift := uint(sub%2) * 4
				for g := 0; g < 8; g++ {
					d := bf16f(binary.LittleEndian.Uint16(blk[2*(g*32+r):]))
					m := bf16f(binary.LittleEndian.Uint16(blk[512+2*(g*32+r):]))
					for t := 0; t < 32; t++ {
						c := g*32 + t
						q := float32((blk[base+c*8] >> shift) & 0xF)
						dst[(br*32+r)*cols+bc*256+c] = bf16Floor(float32(math.FMA(float64(q), float64(d), float64(m))))
					}
				}
			}
		}
	}
}

// bf16Floor is q41_bf16_floor: fp32 to bf16 toward -infinity.
func bf16Floor(x float32) float32 {
	u := math.Float32bits(x)
	if u&0xFFFF != 0 {
		if u&0x80000000 != 0 {
			u += 0x10000
		}
		u &= 0xFFFF0000
	}
	return math.Float32frombits(u)
}

// reorderQ41 is reorder_cpy(dst, src, cols, vb): the row blocks of src (chunks row block major)
// vb at a time, a column block's vb chunks together.
func reorderQ41(dst, src []byte, cols, vb int) {
	bpr := cols / 256
	rows := len(src) / g4Q41 / bpr
	o := 0
	for r := 0; r < rows; r += vb {
		for c := 0; c < bpr; c++ {
			for i := 0; i < vb; i++ {
				rb := r + i
				if rb >= rows {
					rb = 0 // reorder_cpy's padding
				}
				o += copy(dst[o:o+g4Q41], src[(rb*bpr+c)*g4Q41:])
			}
		}
	}
}

// putQ41 writes w (rows x cols) as the overlay reads a projection: packed and reordered with vb.
func putQ41(dst []byte, w []float32, rows, cols, vb int) int {
	n := rows / 32 * (cols / 256) * g4Q41
	tmp := make([]byte, n)
	packQ41(tmp, w, rows, cols, q41Fit)
	reorderQ41(dst[:n], tmp, cols, vb)
	return n
}

// putBlockedBF16 writes w (rows x cols) in bf16 as [row block][k][32] and returns its bytes.
func putBlockedBF16(dst []byte, w []float32, rows, cols int) int {
	for br := 0; br < rows/32; br++ {
		for k := 0; k < cols; k++ {
			for r := 0; r < 32; r++ {
				binary.LittleEndian.PutUint16(dst[2*((br*cols+k)*32+r):], bf16(w[(br*32+r)*cols+k]))
			}
		}
	}
	return rows * cols * 2
}

func g4Parallel(n int, f func(i int)) {
	var wg sync.WaitGroup
	next := make(chan int, n)
	for i := 0; i < n; i++ {
		next <- i
	}
	close(next)
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				f(i)
			}
		}()
	}
	wg.Wait()
}

// G4Config is the text model's config.json fields the overlay needs.
type G4Config struct {
	HiddenSize     int      `json:"hidden_size"`
	NumLayers      int      `json:"num_hidden_layers"`
	NumHeads       int      `json:"num_attention_heads"`
	NumKVHeads     int      `json:"num_key_value_heads"`
	HeadDim        int      `json:"head_dim"`
	GlobalHeadDim  int      `json:"global_head_dim"`
	Intermediate   int      `json:"intermediate_size"`
	PerLayerDim    int      `json:"hidden_size_per_layer_input"`
	KVShared       int      `json:"num_kv_shared_layers"`
	DoubleWide     bool     `json:"use_double_wide_mlp"`
	SlidingWindow  int      `json:"sliding_window"`
	VocabSize      int      `json:"vocab_size"`
	Softcap        float32  `json:"final_logit_softcapping"`
	NormEps        float64  `json:"rms_norm_eps"`
	LayerTypes     []string `json:"layer_types"`
	RopeParameters map[string]struct {
		Theta   float64  `json:"rope_theta"`
		Type    string   `json:"rope_type"`
		Partial *float64 `json:"partial_rotary_factor"`
	} `json:"rope_parameters"`
}

// ParseG4Config reads a Gemma 4 release's config.json (its text_config).
func ParseG4Config(raw []byte) (*G4Config, error) {
	var top struct {
		Text json.RawMessage `json:"text_config"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, err
	}
	if top.Text != nil {
		raw = top.Text
	}
	var c G4Config
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	switch c.HiddenSize {
	case 1536, 2560:
	default:
		return nil, fmt.Errorf("flmdec: Gemma 4 of width %d: FastFlowLM's overlays are E2B's (1536) and E4B's (2560)", c.HiddenSize)
	}
	return &c, nil
}

// Shape is c's shapes for the sequences.
func (c *G4Config) Shape() G4Shape {
	period := 5
	if c.HiddenSize == 2560 {
		period = 6
	}
	return G4Shape{D: c.HiddenSize, Heads: c.NumHeads, KVHeads: c.NumKVHeads, DHLocal: c.HeadDim, DHGlobal: c.GlobalHeadDim,
		Inter: c.Intermediate, PLI: c.PerLayerDim, Layers: c.NumLayers, Shared: c.KVShared, Period: period,
		DoubleWide: c.DoubleWide, Vocab: c.VocabSize, Window: c.SlidingWindow, Softcap: c.Softcap}
}

// InvFreq is layer kind lt's rotary frequencies (head dim / 2 of them, those past the partial
// factor zero), as decoding_layer.cpp's tables.
func (c *G4Config) InvFreq(local bool) []float64 {
	lt, hd := "full_attention", c.GlobalHeadDim
	if local {
		lt, hd = "sliding_attention", c.HeadDim
	}
	rp := c.RopeParameters[lt]
	n := hd / 2
	if rp.Partial != nil {
		n = int(*rp.Partial * float64(hd) / 2)
	}
	inv := make([]float64, hd/2)
	for j := 0; j < n; j++ {
		inv[j] = 1 / math.Pow(rp.Theta, float64(2*j)/float64(hd))
	}
	return inv
}

// g4Checkpoint is a release's text model tensors (names past model.language_model.).
type g4Checkpoint struct {
	files map[string]*safetensors.File
	names map[string]string
	all   []*safetensors.File
}

func openG4Checkpoint(dir string) (*g4Checkpoint, *G4Config, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, nil, err
	}
	c, err := ParseG4Config(raw)
	if err != nil {
		return nil, nil, err
	}
	files := map[string]string{}
	prefix := "model.language_model."
	if _, err := os.Stat(filepath.Join(dir, hostFile)); err == nil { // an export's (WriteG4Export)
		prefix = ""
		f, err := safetensors.Open(filepath.Join(dir, hostFile))
		if err != nil {
			return nil, nil, err
		}
		for _, n := range f.Names() {
			files[n] = hostFile
		}
		f.Close()
	} else if b, err := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json")); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(b, &idx); err != nil {
			return nil, nil, err
		}
		files = idx.WeightMap
	}
	ck := &g4Checkpoint{files: map[string]*safetensors.File{}, names: map[string]string{}}
	open := map[string]*safetensors.File{}
	add := func(file string) (*safetensors.File, error) {
		if f, ok := open[file]; ok {
			return f, nil
		}
		f, err := safetensors.Open(filepath.Join(dir, file))
		if err != nil {
			return nil, err
		}
		if err := f.MapFile(); err != nil {
			return nil, err
		}
		open[file] = f
		ck.all = append(ck.all, f)
		return f, nil
	}
	if len(files) == 0 {
		f, err := add("model.safetensors")
		if err != nil {
			return nil, nil, err
		}
		for _, n := range f.Names() {
			files[n] = "model.safetensors"
		}
	}
	for name, file := range files {
		if !strings.HasPrefix(name, prefix) {
			continue
		}
		f, err := add(file)
		if err != nil {
			return nil, nil, err
		}
		short := strings.TrimPrefix(name, prefix)
		ck.files[short], ck.names[short] = f, name
	}
	return ck, c, nil
}

func (ck *g4Checkpoint) F32(name string) ([]float32, error) {
	f, ok := ck.files[name]
	if !ok {
		return nil, fmt.Errorf("flmdec: no tensor %s", name)
	}
	return f.Float32(ck.names[name])
}

func (ck *g4Checkpoint) Bytes(name string) ([]byte, error) {
	f, ok := ck.files[name]
	if !ok {
		return nil, fmt.Errorf("flmdec: no tensor %s", name)
	}
	return f.Map(ck.names[name])
}

func (ck *g4Checkpoint) Close() {
	for _, f := range ck.all {
		f.Close()
	}
}

// g4ProjImage writes layer l's projections buffer (load_weights' order): q (k v), o, up | gate
// in phases of 512 rows each, down, then in bf16 the per-layer model projection's rows of the
// layer, the per-layer input gate, the per-layer projection.
func g4ProjImage(ck *g4Checkpoint, s G4Shape, l G4Layer, b []byte) error {
	p := fmt.Sprintf("layers.%d.", l.Idx)
	D := s.D
	get := func(n string) ([]float32, error) { return ck.F32(p + n) }
	o := 0
	q, err := get("self_attn.q_proj.weight")
	if err != nil {
		return err
	}
	o += putQ41(b[o:], q, l.DQ, D, 2)
	if !l.Skip {
		for _, n := range []string{"self_attn.k_proj.weight", "self_attn.v_proj.weight"} {
			w, err := get(n)
			if err != nil {
				return err
			}
			o += putQ41(b[o:], w, l.DK, D, 2)
		}
	}
	w, err := get("self_attn.o_proj.weight")
	if err != nil {
		return err
	}
	o += putQ41(b[o:], w, D, l.DQ, 2)
	up, err := get("mlp.up_proj.weight")
	if err != nil {
		return err
	}
	gate, err := get("mlp.gate_proj.weight")
	if err != nil {
		return err
	}
	const phaseRows = 512
	for r := 0; r < l.Inter; r += phaseRows {
		o += putQ41(b[o:], up[r*D:(r+phaseRows)*D], phaseRows, D, 2)
		o += putQ41(b[o:], gate[r*D:(r+phaseRows)*D], phaseRows, D, 2)
	}
	down, err := get("mlp.down_proj.weight")
	if err != nil {
		return err
	}
	o += putQ41(b[o:], down, D, l.Inter, 2)
	plmp, err := ck.F32("per_layer_model_projection.weight")
	if err != nil {
		return err
	}
	o += putBlockedBF16(b[o:], plmp[l.Idx*s.PLI*D:(l.Idx+1)*s.PLI*D], s.PLI, D)
	ig, err := get("per_layer_input_gate.weight")
	if err != nil {
		return err
	}
	o += putBlockedBF16(b[o:], ig, s.PLI, D)
	pp, err := get("per_layer_projection.weight")
	if err != nil {
		return err
	}
	o += putBlockedBF16(b[o:], pp, D, s.PLI)
	if o != l.WBytes {
		return fmt.Errorf("flmdec: layer %d's projections %d bytes, the sequence's %d", l.Idx, o, l.WBytes)
	}
	return nil
}

// g4NormImage writes layer l's norms buffer: input, post attention, pre and post feedforward.
func g4NormImage(ck *g4Checkpoint, s G4Shape, l G4Layer, b []byte) error {
	p := fmt.Sprintf("layers.%d.", l.Idx)
	for i, n := range []string{"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"} {
		w, err := ck.F32(p + n + ".weight")
		if err != nil {
			return err
		}
		putBF16s(b[2*i*s.D:], w)
	}
	return nil
}

// g4AuxBytes is a layer's rope | norms buffer (bf16): rope (DH), q norm, k norm, the per-layer
// input (PLI), its norm (PLI), the post norm (D), the layer scale and padding (32).
func g4AuxBytes(s G4Shape, l G4Layer) int { return (3*l.DH + 2*s.PLI + s.D + 32) * 2 }

// g4AuxImage writes layer l's fixed part of its aux buffer (all but rope and the per-layer input).
func g4AuxImage(ck *g4Checkpoint, s G4Shape, l G4Layer, b []byte) error {
	p := fmt.Sprintf("layers.%d.", l.Idx)
	put := func(off int, name string) error {
		w, err := ck.F32(name)
		if err != nil {
			return err
		}
		putBF16s(b[2*off:], w)
		return nil
	}
	DH := l.DH
	if err := put(DH, p+"self_attn.q_norm.weight"); err != nil {
		return err
	}
	if !l.Skip { // a layer reading another's keys has no k norm (the QAT release holds none)
		if err := put(2*DH, p+"self_attn.k_norm.weight"); err != nil {
			return err
		}
	}
	if err := put(3*DH+s.PLI, "per_layer_projection_norm.weight"); err != nil {
		return err
	}
	if err := put(3*DH+2*s.PLI, p+"post_per_layer_input_norm.weight"); err != nil {
		return err
	}
	return put(3*DH+2*s.PLI+s.D, p+"layer_scalar")
}

// g4HeadImage writes the LM head (the tied embedding, the vocabulary padded): Q4_1 with four row
// blocks interleaved.
func g4HeadImage(ck *g4Checkpoint, s G4Shape, b []byte) error {
	e, err := ck.F32("embed_tokens.weight")
	if err != nil {
		return err
	}
	vp := G4VocabPad(s.Vocab)
	if len(e) < vp*s.D {
		e = append(e, make([]float32, vp*s.D-len(e))...)
	}
	putQ41(b, e, vp, s.D, 4)
	return nil
}
