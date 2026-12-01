// Package mil describes the language model of inclusionAI's Ming-Image-0.2-Design (Ling,
// bailing_moe_v2: Ling-mini-2.0's shape) as MIL programs for Apple's Neural Engine, as the image
// model's text encoder: the image model reads hidden states 5, 12 and 20 of the prompt's rows
// (Ming's selected_hidden_states_layers). The structure follows Ming's
// modeling_bailing_moe_v2.py, as tools/amd/iron_bailing.py's does:
//
//   - every layer pre-normed (input_layernorm, post_attention_layernorm), RMSNorm by weight;
//   - attention: q, k and v one projection (query_key_value), q and k RMS-normed a head at a
//     time, RoPE on the first partial_rotary_factor of each head (rotate_half), no biases, dense
//     the output. Ming's video_rope gives a text row the same position on its three axes, which
//     is plain RoPE;
//   - the first first_k_dense_replace feed-forwards a SwiGLU; the others num_experts SwiGLU
//     experts of moe_intermediate_size, num_experts_per_tok a row, and a shared expert added
//     unweighted. The router: s = sigmoid(logits); the experts in n_group groups, a group scored
//     by its two largest s + expert_bias, only topk_group groups chosen from; weights s over the
//     chosen's sum times routed_scaling_factor.
//
// The Neural Engine cannot pick the experts (no gather), so the model is cut at each layer's
// experts, as Qwen3.6-35B-A3B's on Apple (docs/design/moe.md): a program (TextPart) runs a
// layer's attention, its shared expert and its router's logits, and the host chooses the experts
// and runs them on its CPU in MXFP4 (internal/llm/experts), then adds them to the residual
// and gives the sum, the next layer's hidden state, to the next program.
package mil

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Part is one program of Ming-Image (milpart.Part).
type Part = milpart.Part

type graph = milpart.Graph

func part(name string, body func(g *graph)) *Part {
	return &Part{Name: name, Model: "ming", Body: body}
}

// Hidden are the hidden states the image model reads (Ming's selected_hidden_states_layers):
// hidden state i is layer i's input (0 the embeddings), the last (Ling.Layers) the final norm's
// output, as transformers' output_hidden_states.
var Hidden = []int{5, 12, 20}

// TextScale is what the residual stream is divided by in the programs: the host's embedding
// rows and experts' output, and every layer's output projections (dense, the down projections)
// are scaled down by it; the norms do not change with their input's scale.
const TextScale = 1

// Prefix is the text model's tensors' prefix in the derived checkpoint (Ling-mini-2.0's names;
// Ming's mllm/ has them under model.model.).
const Prefix = "model."

// Ling is the language model's shape (Ming's mllm/config.json llm_config, or a Ling checkpoint's
// config.json).
type Ling struct {
	Hidden, Layers, Heads, KVHeads, HeadDim int
	// RotaryDim is the dimensions of a head RoPE rotates (head_dim x partial_rotary_factor).
	RotaryDim int
	// MLP is the dense layers' SwiGLU width; Inter an expert's, Shared the shared expert's.
	MLP, Inter, Shared int
	Experts, TopK      int
	// Dense is the first layers whose feed-forward is the dense SwiGLU (first_k_dense_replace).
	Dense            int
	Groups, GroupTop int
	RoutedScale      float64
	Theta, Eps       float64
	Vocab            int
}

// ParseLing reads the model's config.json: Ling's own, or Ming's mllm/config.json (llm_config
// beside its vision tower's).
//
// It refuses what is not built here: another model, biases, scaled RoPE, experts routed
// otherwise, or sizes not whole MXFP4 blocks (32).
func ParseLing(raw []byte) (Ling, error) {
	var outer struct {
		LLM json.RawMessage `json:"llm_config"`
	}
	if json.Unmarshal(raw, &outer) == nil && len(outer.LLM) > 0 {
		raw = outer.LLM
	}
	var c struct {
		Type        string         `json:"model_type"`
		Hidden      int            `json:"hidden_size"`
		Layers      int            `json:"num_hidden_layers"`
		Heads       int            `json:"num_attention_heads"`
		KV          int            `json:"num_key_value_heads"`
		HeadDim     int            `json:"head_dim"`
		Partial     *float64       `json:"partial_rotary_factor"`
		MLP         int            `json:"intermediate_size"`
		Inter       int            `json:"moe_intermediate_size"`
		Experts     int            `json:"num_experts"`
		TopK        int            `json:"num_experts_per_tok"`
		Shared      int            `json:"num_shared_experts"`
		Dense       int            `json:"first_k_dense_replace"`
		Groups      int            `json:"n_group"`
		GroupTop    int            `json:"topk_group"`
		RoutedScale float64        `json:"routed_scaling_factor"`
		NormTopK    *bool          `json:"norm_topk_prob"`
		NormSoftmax bool           `json:"norm_softmax"`
		ExpertBias  *bool          `json:"use_expert_bias"`
		QKVBias     bool           `json:"use_qkv_bias"`
		Bias        bool           `json:"use_bias"`
		Theta       float64        `json:"rope_theta"`
		Eps         float64        `json:"rms_norm_eps"`
		Act         string         `json:"hidden_act"`
		Vocab       int            `json:"vocab_size"`
		RopeScaling map[string]any `json:"rope_scaling"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return Ling{}, fmt.Errorf("ming: config.json: %w", err)
	}
	if c.HeadDim == 0 && c.Heads > 0 {
		c.HeadDim = c.Hidden / c.Heads
	}
	partial := 1.0
	if c.Partial != nil {
		partial = *c.Partial
	}
	l := Ling{Hidden: c.Hidden, Layers: c.Layers, Heads: c.Heads, KVHeads: c.KV, HeadDim: c.HeadDim,
		RotaryDim: int(math.Round(float64(c.HeadDim) * partial)), MLP: c.MLP, Inter: c.Inter, Shared: c.Inter * c.Shared,
		Experts: c.Experts, TopK: c.TopK, Dense: c.Dense, Groups: c.Groups, GroupTop: c.GroupTop, RoutedScale: c.RoutedScale,
		Theta: c.Theta, Eps: c.Eps, Vocab: c.Vocab}
	if l.Groups == 0 {
		l.Groups, l.GroupTop = 1, 1
	}
	scaling := ""
	if c.RopeScaling != nil {
		scaling, _ = c.RopeScaling["type"].(string)
		if t, ok := c.RopeScaling["rope_type"].(string); ok {
			scaling = t
		}
	}
	switch {
	case c.Type != "bailing_moe_v2":
		return Ling{}, fmt.Errorf("ming: model_type %q is not bailing_moe_v2", c.Type)
	case c.QKVBias || c.Bias:
		return Ling{}, fmt.Errorf("ming: biases are not built here")
	case c.Act != "" && c.Act != "silu":
		return Ling{}, fmt.Errorf("ming: hidden_act %q (silu supported)", c.Act)
	case c.RopeScaling != nil && (scaling != "video_rope" && scaling != "3D" || c.RopeScaling["factor"] != nil):
		// a text row's three positions are one: plain RoPE (the package's comment)
		return Ling{}, fmt.Errorf("ming: rope_scaling %v is not built here", c.RopeScaling)
	case c.NormTopK != nil && !*c.NormTopK || c.NormSoftmax:
		return Ling{}, fmt.Errorf("ming: experts weighed other than by sigmoid over their sum are not built here")
	case c.ExpertBias != nil && !*c.ExpertBias || c.Shared < 1:
		return Ling{}, fmt.Errorf("ming: routing without the expert bias or a shared expert is not built here")
	case l.Hidden%32 != 0 || l.Inter%32 != 0 || l.Hidden <= 0 || l.Inter <= 0:
		return Ling{}, fmt.Errorf("ming: experts of %d x %d are not whole MXFP4 blocks of 32", l.Hidden, l.Inter)
	case l.Heads <= 0 || l.KVHeads <= 0 || l.Heads%l.KVHeads != 0 || l.Heads*l.HeadDim+2*l.KVHeads*l.HeadDim <= 0:
		return Ling{}, fmt.Errorf("ming: %d heads on %d key-value heads", l.Heads, l.KVHeads)
	case l.RotaryDim <= 0 || l.RotaryDim > l.HeadDim || l.RotaryDim%2 != 0:
		return Ling{}, fmt.Errorf("ming: RoPE over %d of a head's %d", l.RotaryDim, l.HeadDim)
	case l.Experts < l.TopK || l.TopK < 1 || l.Experts%l.Groups != 0 || l.GroupTop < 1 || l.GroupTop > l.Groups:
		return Ling{}, fmt.Errorf("ming: %d of %d experts in %d groups, %d chosen", l.TopK, l.Experts, l.Groups, l.GroupTop)
	case l.Dense < 1 || l.Dense >= l.Layers:
		return Ling{}, fmt.Errorf("ming: %d dense layers of %d (the first part holds them)", l.Dense, l.Layers)
	}
	for _, h := range Hidden {
		if h <= l.Dense || h > l.Layers {
			return Ling{}, fmt.Errorf("ming: hidden state %d of %d layers", h, l.Layers)
		}
	}
	return l, nil
}

// Shape is the routed experts' sizes.
func (l Ling) Shape() experts.Shape {
	return experts.Shape{Hidden: l.Hidden, Inter: l.Inter, Experts: l.Experts, TopK: l.TopK}
}

// Choose is BailingMoeV2Gate's choice for a row from its router's logits and the layer's bias:
// s = sigmoid(logits); the experts in Groups groups of consecutive numbers, a group ranked by
// its two largest s + bias, the TopK of s + bias taken from the GroupTop best groups alone (ties
// to the lower number), each weighed by its s over the chosen's sum (+ 1e-20) times RoutedScale.
// It writes the experts' numbers into idx and their weights into w (TopK long).
func (l Ling) Choose(logits, bias []float32, idx []int, w []float32) {
	n, per := len(logits), len(logits)/l.Groups
	score, key := make([]float32, n), make([]float32, n)
	for e, v := range logits {
		score[e] = float32(1 / (1 + math.Exp(-float64(v))))
		key[e] = score[e] + bias[e]
	}
	sums := make([]float32, l.Groups)
	for g := range sums {
		a, b := float32(math.Inf(-1)), float32(math.Inf(-1)) // the largest two
		for _, v := range key[g*per : (g+1)*per] {
			if v > a {
				a, b = v, a
			} else if v > b {
				b = v
			}
		}
		if per == 1 {
			b = 0
		}
		sums[g] = a + b
	}
	groups := make([]int, l.Groups)
	for g := range groups {
		groups[g] = g
	}
	sort.SliceStable(groups, func(a, b int) bool { return sums[groups[a]] > sums[groups[b]] })
	var order []int
	for _, g := range groups[:l.GroupTop] {
		for e := g * per; e < (g+1)*per; e++ {
			order = append(order, e)
		}
	}
	sort.SliceStable(order, func(a, b int) bool {
		if key[order[a]] != key[order[b]] {
			return key[order[a]] > key[order[b]]
		}
		return order[a] < order[b]
	})
	var sum float32
	for j := range idx {
		idx[j], w[j] = order[j], score[order[j]]
		sum += w[j]
	}
	for j := range w {
		w[j] = w[j] / (sum + 1e-20) * float32(l.RoutedScale)
	}
}

// Layer is the prefix of layer i's tensors.
func Layer(i int) string { return fmt.Sprintf("%slayers.%d.", Prefix, i) }

// ExpertsNames are layer i's experts in the derived checkpoint (DeriveMXFP4's names), as the
// host runs them (experts.MXFP4).
func ExpertsNames(i int) experts.MXFP4 {
	e := Layer(i) + "mlp.experts."
	return experts.MXFP4{GateUpBlocks: e + "gate_up_proj_blocks", GateUpScales: e + "gate_up_proj_scales",
		DownBlocks: e + "down_proj_blocks", DownScales: e + "down_proj_scales"}
}

// ExpertBias is layer i's bias of the choice; ImageBias the image router's.
func ExpertBias(i int) string { return Layer(i) + "mlp.gate.expert_bias" }
func ImageBias(i int) string  { return Layer(i) + "mlp.image_gate.expert_bias" }

// Position is a row's three positions (t, h, w) for Ling's video_rope: a text row's are one.
type Position [3]int

// Rope is the rotary embedding of rows at pos as cos and sin (rows, RotaryDim), laid out as
// Ming's apply_3d_rotary_pos_emb with video_rope composes them: each of the RotaryDim values takes
// one axis's position at the frequency of its index (cat(freqs, freqs) of RotaryDim/2), the first
// 24 alternating h and w, the next 8 t, again 24 and 8 (mrope_section 8, 12, 12 reversed).
func (l Ling) Rope(pos []Position) (cos, sin []float32) {
	D := l.RotaryDim
	half := D / 2
	inv := milpart.InvFreq(D, l.Theta)
	axis := make([]int, D)
	for d := range D {
		j := d % half
		switch {
		case j < 24: // h for the even, w for the odd
			axis[d] = 1 + j%2
		default:
			axis[d] = 0
		}
	}
	cos, sin = make([]float32, len(pos)*D), make([]float32, len(pos)*D)
	for r, p := range pos {
		for d := range D {
			a := float64(float32(float64(p[axis[d]]) * inv[d%half]))
			cos[r*D+d], sin[r*D+d] = float32(math.Cos(a)), float32(math.Sin(a))
		}
	}
	return cos, sin
}

// Embedding is the token embedding table; FinalNorm the norm after the last layer.
const (
	Embedding = Prefix + "word_embeddings.weight"
	FinalNorm = Prefix + "norm.weight"
)

// PartOut is the width of a part's output row (TextPart): the residual after the layer's
// attention plus its shared expert, the experts' input, the text router's logits and the image
// router's (the learned queries' rows take it), side by side.
func (l Ling) PartOut() int { return 2*l.Hidden + 2*l.Experts }

// PartName is the name of the program that ends at layer's experts.
func PartName(layer int) string { return fmt.Sprintf("text_%02d", layer) }

// AttnChunk is the most queries a chunk of a part's attention (causal: a chunk attends to the
// keys up to its last row alone).
const AttnChunk = 512

// TextPart is the program over rows rows that ends at layer's experts: input x (1, rows, hidden),
// the hidden state entering layer (divided by TextScale), the first part's that of layer 0 (the
// embedding rows) whose dense layers it runs whole first; mask (1, 1, rows, rows), 0 where a row
// sees a key (itself and the rows before it) and -10000 elsewhere; cos, sin (1, rows, 1,
// RotaryDim), the rows' rotary embedding (Rope: a text row's three positions are one, a learned
// query's are not). Output (1, rows, PartOut): the residual after layer's attention plus its
// shared expert (divided by TextScale), to which the host adds the routed experts' output; the
// post-attention norm's output, which the experts take; and the routers' logits, gate's then
// image_gate's (their weights kept in fp16: the choice turns on small differences).
func TextPart(l Ling, layer, rows int) *Part {
	first := layer
	if layer == l.Dense {
		first = 0
	}
	return part(PartName(layer), func(g *graph) {
		x := g.Input("x", 1, rows, l.Hidden)
		mask := g.Input("mask", 1, 1, rows, rows)
		cos := g.Input("cos", 1, rows, 1, l.RotaryDim)
		sin := g.Input("sin", 1, rows, 1, l.RotaryDim)
		for i := first; i < layer; i++ {
			x = mlp(g, l, i, attention(g, l, i, x, mask, cos, sin))
		}
		x = attention(g, l, layer, x, mask, cos, sin)
		p := Layer(layer) + "mlp."
		h := g.ScaledRMSNorm(x, Layer(layer)+"post_attention_layernorm.weight", l.Eps)
		logits := g.LinearConst(h, p+"gate.weight", g.Get(p+"gate.weight", l.Experts, l.Hidden), l.Experts, nil)
		image := g.LinearConst(h, p+"image_gate.weight", g.Get(p+"image_gate.weight", l.Experts, l.Hidden), l.Experts, nil)
		sh := g.SwiGLU(h, p+"shared_experts.gate_proj.weight", p+"shared_experts.up_proj.weight", p+"shared_experts.down_proj.weight",
			l.Shared, l.Hidden, 1.0/TextScale)
		g.Output(g.Concat(-1, g.Add(x, sh), h, logits, image))
	})
}

// attention is the first half of layer i: x plus the attention of its norm.
func attention(g *graph, l Ling, i int, x, mask, cos, sin *mlpackage.Var) *mlpackage.Var {
	p := Layer(i)
	R, D := x.Shape[1], l.HeadDim
	h := g.ScaledRMSNorm(x, p+"input_layernorm.weight", l.Eps)
	qkv := g.Linear(h, p+"attention.query_key_value.weight", "", (l.Heads+2*l.KVHeads)*D)
	heads := func(lo, n int, norm string) *mlpackage.Var {
		y := g.Reshape(g.Slice(qkv, 2, lo*D, (lo+n)*D), 1, R, n, D)
		if norm != "" {
			y = g.ScaledRMSNorm(y, p+"attention."+norm+".weight", l.Eps)
			y = partialRope(g, y, cos, sin, l.RotaryDim)
		}
		return g.Transpose(y, 0, 2, 1, 3)
	}
	q := heads(0, l.Heads, "q_norm")
	k := heads(l.Heads, l.KVHeads, "k_norm")
	v := heads(l.Heads+l.KVHeads, l.KVHeads, "")
	o := causal(g, q, k, v, mask, 1/math.Sqrt(float64(D)))
	return g.Add(x, g.LinearS(g.Merge(o), p+"attention.dense.weight", "", l.Hidden, 1.0/TextScale))
}

// mlp is the second half of dense layer i: x plus the SwiGLU of its norm.
func mlp(g *graph, l Ling, i int, x *mlpackage.Var) *mlpackage.Var {
	p := Layer(i)
	h := g.ScaledRMSNorm(x, p+"post_attention_layernorm.weight", l.Eps)
	return g.Add(x, g.SwiGLU(h, p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight", p+"mlp.down_proj.weight", l.MLP, l.Hidden, 1.0/TextScale))
}

// partialRope rotates the first dim values of each head of y (1, rows, heads, head_dim) and
// leaves the rest.
func partialRope(g *graph, y, cos, sin *mlpackage.Var, dim int) *mlpackage.Var {
	D := y.Shape[3]
	if dim == D {
		return g.ApplyRope(y, cos, sin)
	}
	return g.Concat(3, g.ApplyRope(g.Slice(y, 3, 0, dim), cos, sin), g.Slice(y, 3, dim, D))
}

// causal is the attention of q (1, heads, rows, d) over k, v (1, kv heads, rows, d) under mask,
// AttnChunk queries at a time, each chunk over the keys up to its last row (the later ones are
// masked anyway).
func causal(g *graph, q, k, v, mask *mlpackage.Var, scale float64) *mlpackage.Var {
	R := q.Shape[2]
	if R <= AttnChunk {
		return g.SDPAGrouped(q, k, v, scale, func() *mlpackage.Var { return mask })
	}
	var outs []*mlpackage.Var
	for lo := 0; lo < R; lo += AttnChunk {
		hi := min(lo+AttnChunk, R)
		m := g.Slice(g.Slice(mask, 2, lo, hi), 3, 0, hi)
		outs = append(outs, g.SDPAGrouped(g.Slice(q, 2, lo, hi), g.Slice(k, 2, 0, hi), g.Slice(v, 2, 0, hi), scale,
			func() *mlpackage.Var { return m }))
	}
	return g.Concat(2, outs...)
}
