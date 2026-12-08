package mil

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// DitScale divides the DiT's residual streams in its programs: x_embedder, cap_embedder and the
// blocks' post norms carry it; the norms do not see it.
const DitScale = 8

// CapQueries is the rows of the first caption, the learned queries' (Ming's img_gen_scales 16:
// 16 x 16), which come before the text's.
const CapQueries = 256

// Dit is Ming-Image's DiffusionTransformer (transformer/config.json; Z-Image's single-stream DiT)
// at one picture size and caption bucket: the image's patches' rows, then the caption's
// (CapQueries rows of the connector's output through cap_embedder, then the text's rows of
// proj_directvlm, then pads, CapRows in all), every block over both.
type Dit struct {
	Width, Height int
	Hidden        int // dim (3840)
	Heads         int
	HeadDim       int
	MLP           int // dim / 3 * 8 (10240)
	Latent        int // a 2 x 2 patch of the VAE's 16 channels (64)
	CapFeat       int // the first caption's width (2560)
	Layers        int
	Refiners      int
	Axes          []int
	AxesLens      []int
	Theta         float64
	Eps           float64
	TScale        float64
	// CapRows is the caption's rows the programs take (a bucket: Ming pads its caption to a
	// multiple of 32, the host further, the pads masked as keys).
	CapRows int
	// Refs is the reference images of an edit (0 or 1): their latents' rows follow the picture's
	// as further frames (Ming's patchify_and_embed of image_ref), each a step on the first
	// position axis, attended to and refined as the picture's; the output is the picture's alone.
	Refs int
	// Fixed, when not 0, is the frames' rows whatever the picture and its reference: the programs
	// of an NPU whose graphs share no weight (Qualcomm's Hexagon NPU, qnn.go), one set for every
	// size (and edit) whose rows it holds. The host fills the rows past the frames with zeros,
	// their rotary tables too, and the input mask (1, 1, 1, Fixed + CapRows) takes their keys and
	// the caption's pads out of the attention (the noise refiner's its first Fixed), which scores
	// QChunk queries at a time with the heads together. The last group gives every fixed row.
	// Width, Height and Refs are then not read by the groups.
	Fixed, QChunk int
}

// GH and GW are the patches' rows and columns; ImageRows their count; Rows every row.
func (c Dit) GH() int        { return c.Height / 16 }
func (c Dit) GW() int        { return c.Width / 16 }
func (c Dit) ImageRows() int { return c.GH() * c.GW() }
func (c Dit) Rows() int      { return c.FrameRows() + c.CapRows }

// FrameRows is the rows of the picture and its references' frames.
func (c Dit) FrameRows() int {
	if c.Fixed > 0 {
		return c.Fixed
	}
	return c.ImageRows() * (1 + c.Refs)
}

// TextRows is the most rows of the second caption (the text's) the bucket holds.
func (c Dit) TextRows() int { return c.CapRows - CapQueries }

// ReadDit reads root/transformer/config.json for a w x h picture and a caption of capRows rows.
func ReadDit(root string, w, h, capRows int) (Dit, error) {
	b, err := os.ReadFile(filepath.Join(root, "transformer", "config.json"))
	if err != nil {
		return Dit{}, err
	}
	var cfg struct {
		Class    string   `json:"_class_name"`
		Patch    []int    `json:"all_patch_size"`
		FPatch   []int    `json:"all_f_patch_size"`
		In       int      `json:"in_channels"`
		Dim      int      `json:"dim"`
		Heads    int      `json:"n_heads"`
		KV       int      `json:"n_kv_heads"`
		Layers   int      `json:"n_layers"`
		Refiners int      `json:"n_refiner_layers"`
		QKNorm   bool     `json:"qk_norm"`
		Cap      int      `json:"cap_feat_dim"`
		Theta    float64  `json:"rope_theta"`
		TScale   float64  `json:"t_scale"`
		Axes     []int    `json:"axes_dims"`
		AxesLens []int    `json:"axes_lens"`
		Eps      float64  `json:"norm_eps"`
		Padding  string   `json:"alignment_padding_mode"`
		Multi    bool     `json:"multi_frame_output"`
		Siglip   *float64 `json:"siglip_feat_dim"`
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return Dit{}, fmt.Errorf("ming: transformer/config.json: %w", err)
	}
	hd := 0
	if cfg.Heads > 0 {
		hd = cfg.Dim / cfg.Heads
	}
	sum := 0
	for _, a := range cfg.Axes {
		sum += a
	}
	switch {
	case cfg.Class != "DiffusionTransformer":
		return Dit{}, fmt.Errorf("ming: the transformer is %s, not DiffusionTransformer", cfg.Class)
	case len(cfg.Patch) != 1 || cfg.Patch[0] != 2 || len(cfg.FPatch) != 1 || cfg.FPatch[0] != 1:
		return Dit{}, fmt.Errorf("ming: patches %v x %v (2 x 1 supported)", cfg.Patch, cfg.FPatch)
	case cfg.KV != cfg.Heads || !cfg.QKNorm:
		return Dit{}, fmt.Errorf("ming: %d heads on %d kv heads, qk_norm %v", cfg.Heads, cfg.KV, cfg.QKNorm)
	case len(cfg.Axes) != 3 || sum != hd || len(cfg.AxesLens) != 3:
		return Dit{}, fmt.Errorf("ming: rotary axes %v for heads of %d", cfg.Axes, hd)
	case cfg.Padding != "zero_masked" || cfg.Multi:
		return Dit{}, fmt.Errorf("ming: alignment padding %q, multi-frame %v (zero_masked, single frame supported)", cfg.Padding, cfg.Multi)
	case w <= 0 || h <= 0 || w%16 != 0 || h%16 != 0 || (w/16)*(h/16)%32 != 0:
		return Dit{}, fmt.Errorf("ming: %dx%d: sides in multiples of 16 and patches a multiple of 32", w, h)
	case capRows <= CapQueries || capRows%32 != 0:
		return Dit{}, fmt.Errorf("ming: a caption of %d rows (more than %d, a multiple of 32)", capRows, CapQueries)
	}
	return Dit{Width: w, Height: h, Hidden: cfg.Dim, Heads: cfg.Heads, HeadDim: hd, MLP: cfg.Dim / 3 * 8, Latent: 4 * cfg.In,
		CapFeat: cfg.Cap, Layers: cfg.Layers, Refiners: cfg.Refiners, Axes: cfg.Axes, AxesLens: cfg.AxesLens, Theta: cfg.Theta,
		Eps: cfg.Eps, TScale: cfg.TScale, CapRows: capRows}, nil
}

// ModsPerBlock is a modulated block's rows of the program's mods: 1 + scale_msa, tanh(gate_msa),
// 1 + scale_mlp, tanh(gate_mlp) (the host's, from the timestep).
const ModsPerBlock = 4

// HeadsOutScale scales the attention's output projection and the feed-forward's down projection
// of the programs with the heads together (QChunk: the Hexagon NPU's): their outputs go into a
// norm (attention_norm2, ffn_norm2) that the scale does not change, and at 1 the attention's
// projection overflowed fp16 on the HTP (the first noise refiner block at 512 x 512: its input at
// most 410, its output past 65504 in 4096 values, then NaN everywhere; at 1/16 the feed-forward's
// reached 17808).
const HeadsOutScale = 1.0 / 64

// HeadChunk is the queries the attention takes at a time, a head at a time.
const HeadChunk = 1024

// headChunk is the queries the attention of rows takes at a time: HeadChunk, or half the rows (a
// multiple of 64) when they are more than one chunk and less than two, as FLUX.2 klein's (512 x
// 512's 1536 rows as 1024 and 512 queries left coreai-build's h15g program unloadable,
// docs/known-issues.md 12).
func headChunk(rows int) int {
	if rows > HeadChunk && rows < 2*HeadChunk {
		return (rows/2 + 63) / 64 * 64
	}
	return HeadChunk
}

type ditGraph struct {
	*graph
	c        Dit
	cos, sin *mlpackage.Var // (1, rows, 1, head_dim): the rows' rotary embedding, RopePerm's order
	kbias    *mlpackage.Var // (1, 1, 1, caption rows): 0 for a key, -10000 for a pad
	m        *mlpackage.Var // (1, mods, hidden)
	mask     *mlpackage.Var // (1, 1, 1, rows): a Dit of Fixed rows' input mask, else nil
	// layerBias gives each block after the first a kbias input of its own (KeyBiasInput): on
	// an M2 the Neural Engine's compiler fails a program at 1024 x 1024 whose blocks after the
	// first add one input to their scores ("Compiler internal error: Spiller: symbol not
	// freed"; a copy of it made in each block fails the same, inputs of their own compile)
	layerBias bool
	biases    int // the blocks that took a kbias
}

// KeyBiasInput reports whether a DiT program's input name is a kbias (KeyBias's values): kbias,
// and kbias1, kbias2... of DitGroup's blocks after the first.
func KeyBiasInput(name string) bool { return strings.HasPrefix(name, "kbias") }

// keyBias is the kbias of the next block that masks the caption's pads.
func (d *ditGraph) keyBias() *mlpackage.Var {
	d.biases++
	if !d.layerBias || d.biases == 1 {
		return d.kbias
	}
	return d.Input(fmt.Sprintf("kbias%d", d.biases-1), 1, 1, 1, d.c.CapRows)
}

// mod is modulation row r (1, 1, hidden).
func (d *ditGraph) mod(r int) *mlpackage.Var { return d.Slice(d.m, 1, r, r+1) }

// norm is RMSNorm over the last axis with the named weight times s (the residual's DitScale
// folded into a post norm's weight).
func (d *ditGraph) norm(x *mlpackage.Var, name string, s float32) *mlpackage.Var {
	w := append([]float32(nil), d.Get(name, x.Shape[len(x.Shape)-1])...)
	for i := range w {
		w[i] *= s
	}
	return d.RMSNormWith(d.AbsScaled(x, -1), name, w, d.c.Eps, 1)
}

// attention is a block's attention of h's rows (1, n, hidden) over themselves: q and k RMS-normed
// a head at a time (q's norm holds 1 / sqrt(head_dim)), turned by the rows' rotary embedding
// (rows lo..lo+n of the program's), the keys of the caption's pads (from capAt, -1 for none)
// masked. A head at a time, HeadChunk queries at a time, the image's keys and the caption's as
// score tensors of their own.
func (d *ditGraph) attention(p string, h *mlpackage.Var, lo, capAt int) *mlpackage.Var {
	c := d.c
	n, H, D := h.Shape[1], c.Heads, c.HeadDim
	E := H * D
	cos, sin := d.cos, d.sin
	if lo != 0 || n != d.cos.Shape[1] {
		cos, sin = d.Slice(d.cos, 1, lo, lo+n), d.Slice(d.sin, 1, lo, lo+n)
	}
	head := func(name, norm string, sc float32) *mlpackage.Var {
		y := d.Reshape(d.Linear(h, p+"attention."+name+".weight", "", E), 1, n, H, D)
		if norm != "" {
			y = d.ApplyRope(d.norm(y, p+"attention."+norm+".weight", sc), cos, sin)
		}
		return d.Transpose(y, 0, 2, 1, 3)
	}
	q := head("to_q", "norm_q", float32(1/math.Sqrt(float64(D))))
	k := head("to_k", "norm_k", 1)
	v := head("to_v", "", 1)
	if d.mask != nil {
		m := d.mask
		if capAt < 0 { // the noise refiner over the frames' rows alone
			m = d.Slice(d.mask, 3, 0, n)
		}
		return d.LinearS(d.Merge(d.QChunkAttention(q, k, v, 1, m, c.QChunk)), p+"attention.to_out.0.weight", "", E, HeadsOutScale)
	}
	if c.QChunk > 0 && capAt <= 0 { // the heads together (DitCap's on the Hexagon NPU), the caption's pads masked
		var m *mlpackage.Var
		if capAt == 0 {
			m = d.keyBias()
		}
		return d.LinearS(d.Merge(d.QChunkAttention(q, k, v, 1, m, c.QChunk)), p+"attention.to_out.0.weight", "", E, HeadsOutScale)
	}
	o := milpart.HeadOptions{Chunk: headChunk(n), DivideParts: true}
	if capAt >= 0 {
		o.Split, o.Bias = capAt, d.keyBias()
	}
	return d.LinearS(d.Merge(d.HeadAttention(q, k, v, o)), p+"attention.to_out.0.weight", "", E, 1)
}

// block is TransformerBlock p over x (1, n, hidden) divided by DitScale: with modulation (mods
// rows r..r+3) or without (the context refiner).
func (d *ditGraph) block(p string, x *mlpackage.Var, lo, capAt, r int) *mlpackage.Var {
	mod := r >= 0
	h := d.norm(x, p+"attention_norm1.weight", 1)
	if mod {
		h = d.Mul(h, d.mod(r))
	}
	a := d.norm(d.attention(p, h, lo, capAt), p+"attention_norm2.weight", 1.0/DitScale)
	if mod {
		a = d.Mul(a, d.mod(r+1))
	}
	x = d.Add(x, a)
	h = d.norm(x, p+"ffn_norm1.weight", 1)
	if mod {
		h = d.Mul(h, d.mod(r+2))
	}
	down := float32(1)
	if d.c.QChunk > 0 {
		down = HeadsOutScale
	}
	f := d.SwiGLU(h, p+"feed_forward.w1.weight", p+"feed_forward.w3.weight", p+"feed_forward.w2.weight", d.c.MLP, d.c.Hidden, down)
	f = d.norm(f, p+"ffn_norm2.weight", 1.0/DitScale)
	if mod {
		f = d.Mul(f, d.mod(r+3))
	}
	return d.Add(x, f)
}

func newDitGraph(g *graph, c Dit, rows, mods int) *ditGraph {
	d := &ditGraph{graph: g, c: c}
	d.cos = g.Input("cos", 1, rows, 1, c.HeadDim)
	d.sin = g.Input("sin", 1, rows, 1, c.HeadDim)
	if c.Fixed > 0 {
		d.mask = g.Input("mask", 1, 1, 1, rows)
	} else {
		d.kbias = g.Input("kbias", 1, 1, 1, c.CapRows)
	}
	if mods > 0 {
		d.m = g.Input("mods", 1, mods, c.Hidden)
	}
	return d
}

// DitCap is the caption's program, run once a picture: input c1 (1, CapQueries, cap_feat), the
// connector's rows; c2 (1, TextRows, hidden), the text's rows of proj_directvlm and zeros past
// them; cos, sin (1, CapRows, 1, head_dim) the caption's rotary embedding (CaptionRope); kbias
// (1, 1, 1, CapRows). cap_embedder on c1, the two side by side, then the context refiner's
// blocks; output (1, CapRows, hidden) divided by DitScale.
func DitCap(c Dit) *Part {
	return part(fmt.Sprintf("dit_cap_c%d", c.CapRows), func(g *graph) {
		c1 := g.Input("c1", 1, CapQueries, c.CapFeat)
		c2 := g.Input("c2", 1, c.TextRows(), c.Hidden)
		d := newDitGraph(g, c, c.CapRows, 0)
		w := append([]float32(nil), g.Get("dit.cap_embedder.0.weight", c.CapFeat)...)
		h := g.RMSNormWith(g.AbsScaled(c1, -1), "dit.cap_embedder.0.weight", w, c.Eps, 1)
		h = g.LinearBias(h, "dit.cap_embedder.1.weight", "dit.cap_embedder.1.bias", "", c.Hidden)
		x := g.Scale(g.Concat(1, h, c2), 1.0/DitScale)
		for i := 0; i < c.Refiners; i++ {
			x = d.block(fmt.Sprintf("dit.context_refiner.%d.", i), x, 0, 0, -1)
		}
		g.Output(x)
	})
}

// DitGroups splits the DiT's layers into programs of at most per blocks each, the first group's
// noise refiners counted among its blocks (it holds per - Refiners layers, at least one): the
// pipeline holds two groups that follow each other (the one running, the next loading), so the
// largest two decide the Neural Engine's peak, and a first group of per layers and the refiners
// besides would be the largest.
func DitGroups(c Dit, per int) [][2]int {
	n := max(1, per-c.Refiners)
	out := [][2]int{{0, min(n, c.Layers)}}
	for first := n; first < c.Layers; first += per {
		out = append(out, [2]int{first, min(per, c.Layers-first)})
	}
	return out
}

// DitMods is the rows of mods the group of layers first..first+count-1 takes: the noise
// refiner's blocks' too in the first, the final layer's 1 + scale in the last.
func DitMods(c Dit, first, count int) int {
	n := ModsPerBlock * count
	if first == 0 {
		n += ModsPerBlock * c.Refiners
	}
	if first+count == c.Layers {
		n++
	}
	return n
}

// DitGroup is the layers first..first+count-1 over the image's rows then the caption's: input x
// (1, Rows, hidden) divided by DitScale; for the first group x is the latents' patches (1,
// ImageRows, Latent: (row, column) of 2 x 2 patches, each (dy, dx, channel)), which x_embedder
// embeds and the noise refiner's blocks run on alone, and cap (1, CapRows, hidden) DitCap's
// output. cos, sin (1, Rows, 1, head_dim) (Rope), kbias as DitCap's and kbias1, kbias2... the
// same for the layers after the first (KeyBiasInput), mods (1, DitMods, hidden):
// the noise refiner's blocks' rows (first group), the layers', then the final layer's 1 + scale
// (last group). The last group ends with the final layer of the image's rows: output (1,
// ImageRows, Latent), the DiT's output for the patches; else the residual stream.
func DitGroup(c Dit, first, count int) *Part {
	name := fmt.Sprintf("dit_%02d_c%d", first, c.CapRows)
	if c.Fixed > 0 {
		name = fmt.Sprintf("dit_%02d_f%d_c%d", first, c.Fixed, c.CapRows)
	} else if c.Refs > 0 {
		name += fmt.Sprintf("_r%d", c.Refs)
	}
	return part(name, func(g *graph) {
		N, F, R, E := c.ImageRows(), c.FrameRows(), c.Rows(), c.Hidden
		d := newDitGraph(g, c, R, DitMods(c, first, count))
		d.layerBias = true
		r := 0
		var x *mlpackage.Var
		if first == 0 {
			p := g.Input("x", 1, F, c.Latent)
			cp := g.Input("cap", 1, c.CapRows, E)
			x = g.Scale(g.LinearBias(p, "dit.all_x_embedder.2-1.weight", "dit.all_x_embedder.2-1.bias", "", E), 1.0/DitScale)
			for i := 0; i < c.Refiners; i++ {
				x = d.block(fmt.Sprintf("dit.noise_refiner.%d.", i), x, 0, -1, r)
				r += ModsPerBlock
			}
			x = g.Concat(1, x, cp)
		} else {
			x = g.Input("x", 1, R, E)
		}
		for j := 0; j < count; j++ {
			x = d.block(fmt.Sprintf("dit.layers.%d.", first+j), x, 0, F, r)
			r += ModsPerBlock
		}
		if first+count == c.Layers {
			if c.Fixed > 0 {
				N = c.Fixed
			}
			h := g.Mul(g.AbsScaledLayerNorm(g.Slice(x, 1, 0, N), 1e-6), d.mod(r))
			x = g.LinearBias(h, "dit.all_final_layer.2-1.linear.weight", "dit.all_final_layer.2-1.linear.bias", "", c.Latent)
		}
		g.Output(x)
	})
}

// Rope is the rotary embedding of every row (the image's, then the caption's) as cos and sin
// (rows, head_dim) in RopePerm's order: pair i (values i and i + d/2) at frequency i of the axes'
// (32, 48, 48 at theta 256). capLen is the caption's rows before Ming's own padding
// (CapQueries + the text's), which sets the positions: the caption's row l at (1 + l, 0, 0), the
// image's patch (y, x) at (caption padded to 32 + 1, y, x).
func Rope(c Dit, capLen int) (cos, sin []float32) {
	capPadded := (capLen + 31) / 32 * 32
	pos := make([][3]int, 0, c.Rows())
	for f := 0; f <= c.Refs; f++ {
		for y := 0; y < c.GH(); y++ {
			for x := 0; x < c.GW(); x++ {
				pos = append(pos, [3]int{capPadded + 1 + f, y, x})
			}
		}
	}
	for l := 0; l < c.CapRows; l++ {
		pos = append(pos, [3]int{1 + l, 0, 0})
	}
	return ropeOf(c, pos)
}

// CaptionRope is Rope's rows of the caption alone (DitCap's).
func CaptionRope(c Dit, capLen int) (cos, sin []float32) {
	cs, sn := Rope(c, capLen)
	o := c.FrameRows() * c.HeadDim
	return cs[o:], sn[o:]
}

// ImageRope is Rope's rows of the image alone.
func ImageRope(c Dit, capLen int) (cos, sin []float32) {
	cs, sn := Rope(c, capLen)
	o := c.FrameRows() * c.HeadDim
	return cs[:o], sn[:o]
}

func ropeOf(c Dit, pos [][3]int) (cos, sin []float32) {
	D := c.HeadDim
	half := D / 2
	type freq struct {
		axis int
		f    float64
	}
	var fs []freq
	for a, dim := range c.Axes {
		for k := 0; k < dim/2; k++ {
			fs = append(fs, freq{a, 1 / math.Pow(c.Theta, float64(2*k)/float64(dim))})
		}
	}
	cos, sin = make([]float32, len(pos)*D), make([]float32, len(pos)*D)
	for r, p := range pos {
		for i, f := range fs {
			// Ming's precompute_freqs_cis: the angles in float64, then float32
			a := float64(float32(float64(p[f.axis]) * f.f))
			cs, sn := float32(math.Cos(a)), float32(math.Sin(a))
			cos[r*D+i], cos[r*D+i+half] = cs, cs
			sin[r*D+i], sin[r*D+i+half] = sn, sn
		}
	}
	return cos, sin
}

// KeyBias is DitCap's and DitGroup's kbias for a caption of capLen rows: 0 for them, -10000 for
// the pads past them.
func KeyBias(c Dit, capLen int) []float32 {
	b := make([]float32, c.CapRows)
	for i := capLen; i < c.CapRows; i++ {
		b[i] = -1e4
	}
	return b
}

// Directvlm is proj_directvlm (mlp/: an RMSNorm over Ling's hidden states 5, 12 and 20 side by
// side, then a linear to the DiT's width) over a text bucket of rows rows: input x (1, rows,
// 3 x Ling's hidden), output (1, rows, hidden), DitCap's c2 (the host zeroes the pads' rows).
func Directvlm(rows, hidden int) *Part {
	return part(fmt.Sprintf("directvlm_t%d", rows), func(g *graph) {
		const in = 3 * 2048
		x := g.Input("x", 1, rows, in)
		w := append([]float32(nil), g.Get("mlp.proj_directvlm.0.weight", in)...)
		h := g.RMSNormWith(g.AbsScaled(x, -1), "mlp.proj_directvlm.0.weight", w, 1e-5, 1)
		g.Output(g.LinearBias(h, "mlp.proj_directvlm.1.weight", "mlp.proj_directvlm.1.bias", "", hidden))
	})
}
