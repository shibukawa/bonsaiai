package qwen3

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

type builder struct {
	*blocks.Graph
	cfg  *Config
	opts llm.Options
	seq  int
	d    int
	end  int // one past the last layer built

	cos, sin, mask *mlpackage.Var
}

// Build writes the program for the model into b and returns its inputs and outputs, x and y
// first. x is the fp16 token embeddings (1, seq, hidden), the rows of the table as they are, or
// the hidden state entering layer Start; y is the logits (1, seq, vocab) or a hidden state. With
// opts.Cache, the KV cache of each layer (kv_k_N, kv_v_N), the mask and the rotary tables (mask,
// rope_cos, rope_sin) are inputs and the step's keys and values outputs, as llm.Cached
// describes; with opts.Paged as well, every layer's attention runs on the host between the parts
// (llm.Paged); the first part then has no layers (llm.NoLayers) and outputs layer 0's.
func Build(b *mlpackage.Builder, cfg *Config, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	if opts.Group == 0 {
		opts.Group = 16
	}
	if opts.Format == "" {
		opts.Format = "lut4"
	}
	switch {
	case opts.Layers == llm.NoLayers:
		if opts.Start != 0 || opts.Paged <= 0 {
			return nil, nil, fmt.Errorf("qwen3: no layers (NoLayers) is the part before layer 0's attention of a program split at it (Paged)")
		}
		opts.Layers = 0
	case opts.Layers <= 0 || opts.Start+opts.Layers > cfg.NumLayers:
		opts.Layers = cfg.NumLayers - opts.Start
	}
	if opts.Paged > 0 && opts.Cache <= 0 {
		return nil, nil, fmt.Errorf("qwen3: a program split at its attention (Paged) needs a KV cache")
	}
	if opts.LastRow && opts.Cache <= 0 {
		return nil, nil, fmt.Errorf("qwen3: the logits of the last row alone (LastRow) are of a program with a KV cache")
	}
	m := &builder{Graph: &blocks.Graph{Name: "qwen3", B: b, W: w, Opts: opts}, cfg: cfg, opts: opts, seq: opts.Seq, d: cfg.HiddenSize,
		end: opts.Start + opts.Layers}
	err = blocks.Run(func() {
		x := b.Input("x", mlpackage.Float16, 1, m.seq, m.d)
		// Nothing comes between the embedding lookup and layer 0.
		h := x
		for i := opts.Start; i < m.end; i++ {
			if i == opts.Start && m.paged() {
				h = m.afterAttention(i, h) // the host attended between the parts, before layer 0 too
				continue
			}
			h = m.layer(i, h)
		}
		if m.end < cfg.NumLayers && m.paged() {
			m.beforeAttention(m.end, h) // the host attends next; y is the hidden state entering end
		}
		var y *mlpackage.Var
		if m.end < cfg.NumLayers || opts.NoHead {
			y = m.IdentityY(h)
		} else {
			if opts.LastRow {
				h = m.LastRow(h, m.Input("last", 1, 1, m.seq))
			}
			y = m.head(h)
		}
		ins, outs = m.Features(x, y)
	})
	return ins, outs, err
}

// head is the final norm and lm_head (Qwen3ForCausalLM), the embeddings when they are tied.
func (m *builder) head(h *mlpackage.Var) *mlpackage.Var {
	return m.Linear(m.norm(h, "model.norm.weight", m.d), m.cfg.head(), "y", m.cfg.VocabSize)
}

// normScale is how much the norms scale their input down before taking the squares, which
// overflow fp16 past 256: Qwen3-0.6B's residual reaches 8141 from layer 2 on. The scaled input is
// what is normalized, so the norm does not change (with the epsilon scaled to match), and the
// weights stay as they are (Gemma 4's norm). The norm before layer 0 reads the token embeddings
// (Qwen3-0.6B's up to about 0.1), whose squares scaled down would fall under fp16's smallest
// values, so it takes them as they are (scale 1).
const normScale = 64

// norm is Qwen3RMSNorm over the last axis (size n): x normalized, times the named weight.
func (m *builder) norm(x *mlpackage.Var, name string, n int) *mlpackage.Var {
	return m.normScaled(x, name, n, normScale)
}

// normScaled is norm with the input scaled down by scale before its squares (blocks.RMSNormScaled).
func (m *builder) normScaled(x *mlpackage.Var, name string, n int, scale float64) *mlpackage.Var {
	return m.RMSNormScaled(x, name, m.Get(name, n), m.cfg.NormEps, scale)
}

// inputNorm is layer i's input_layernorm: on the token embeddings as they are before layer 0
// (normScale).
func (m *builder) inputNorm(i int, h *mlpackage.Var) *mlpackage.Var {
	scale := float64(normScale)
	if i == 0 {
		scale = 1
	}
	return m.normScaled(h, layerPrefix(i)+"input_layernorm.weight", m.d, scale)
}

// paged reports whether the layers' attention runs on the host between the parts (Options.Paged).
func (m *builder) paged() bool { return m.opts.Paged > 0 && m.opts.Cache > 0 }

// layer is Qwen3DecoderLayer: the attention and the MLP, each after a norm and added to the
// residual.
func (m *builder) layer(i int, h *mlpackage.Var) *mlpackage.Var {
	if m.paged() {
		m.Fail("layer %d's attention runs on the host: a part must start or end at it", i)
	}
	return m.layerRest(i, m.attention(i, m.inputNorm(i, h)), h)
}

// beforeAttention is the start of layer i, whose attention the host runs (llm.Paged): it outputs
// the queries attn_q_N and the step's keys and values kv_k_N_new and kv_v_N_new.
func (m *builder) beforeAttention(i int, h *mlpackage.Var) {
	q, k, v := m.qkv(i, m.inputNorm(i, h))
	m.Output(q, fmt.Sprintf("attn_q_%d", i))
	m.OutputKV(i, k, v)
}

// afterAttention is the rest of layer i from its attention's output with the tokens first,
// attn_ot_N (1, seq, heads, head_dim), which the host lays out (llm.Paged), with x the hidden
// state entering the layer.
func (m *builder) afterAttention(i int, x *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	o := m.Input(fmt.Sprintf("attn_ot_%d", i), 1, m.seq, c.NumHeads, c.HeadDim)
	o = m.Op("reshape", map[string]any{"x": o, "shape": m.B.Ints(1, int32(m.seq), int32(c.NumHeads*c.HeadDim))}, 1, m.seq, c.NumHeads*c.HeadDim)
	return m.layerRest(i, m.Linear(o, layerPrefix(i)+"self_attn.o_proj.weight", "", m.d), x)
}

// layerRest is a layer after its attention (a, o_proj's output), given the hidden state entering
// the layer.
func (m *builder) layerRest(i int, a, residual *mlpackage.Var) *mlpackage.Var {
	h := m.Op("add", map[string]any{"x": residual, "y": a}, residual.Shape...)
	f := m.mlp(i, m.norm(h, layerPrefix(i)+"post_attention_layernorm.weight", m.d))
	return m.Op("add", map[string]any{"x": h, "y": f}, h.Shape...)
}

// mlpSplit is the widest intermediate the MLP computes in one piece: the Neural Engine's axis
// limit. Qwen2.5-Coder-7B's 18944 in one piece left every part off the Neural Engine (an MLP of
// its size 18.3 ms a call on the CPU against 2.49 ms in two, M1, Core AI). A variable for the
// tests.
var mlpSplit = llm.NeuralEngineMaxDim

// mlp is Qwen3MLP: down_proj(silu(gate_proj(x)) * up_proj(x)). An intermediate over mlpSplit is
// computed in pieces of whole 32 columns, each with its rows of gate_proj and up_proj and its
// columns of down_proj (blocks.MatrixSlice: the blocks of the matrices palettized whole), the
// downs added.
func (m *builder) mlp(i int, h *mlpackage.Var) *mlpackage.Var {
	p := layerPrefix(i) + "mlp."
	f, d := m.cfg.IntermediateSize, m.d
	if f <= mlpSplit {
		gate := m.SiLU(m.Linear(h, p+"gate_proj.weight", "", f))
		up := m.Linear(h, p+"up_proj.weight", "", f)
		g := m.Op("mul", map[string]any{"x": gate, "y": up}, gate.Shape...)
		return m.Linear(g, p+"down_proj.weight", "", d)
	}
	n := (f + mlpSplit - 1) / mlpSplit
	piece := (f/n + 31) / 32 * 32
	sh := append([]int{}, h.Shape[:len(h.Shape)-1]...)
	var sum *mlpackage.Var
	for a := 0; a < f; a += piece {
		b := min(a+piece, f)
		ps := append(append([]int{}, sh...), b-a)
		gate := m.Op("linear", map[string]any{"x": h, "weight": m.MatrixSlice(p+"gate_proj.weight", f, d, a, b, 0, d)}, ps...)
		up := m.Op("linear", map[string]any{"x": h, "weight": m.MatrixSlice(p+"up_proj.weight", f, d, a, b, 0, d)}, ps...)
		g := m.Op("mul", map[string]any{"x": m.SiLU(gate), "y": up}, ps...)
		y := m.Op("linear", map[string]any{"x": g, "weight": m.MatrixSlice(p+"down_proj.weight", d, f, 0, d, a, b)}, h.Shape...)
		if sum == nil {
			sum = y
		} else {
			sum = m.Op("add", map[string]any{"x": sum, "y": y}, h.Shape...)
		}
	}
	return sum
}

// ropeTables returns the cos and sin tables (1, seq, 1, head_dim): constants for positions
// 0..seq-1, or inputs that StepInputs fills with a KV cache.
func (m *builder) ropeTables() (cos, sin *mlpackage.Var) {
	if m.cos == nil {
		hd := m.cfg.HeadDim
		if m.opts.Cache > 0 {
			m.cos, m.sin = m.Input("rope_cos", 1, m.seq, 1, hd), m.Input("rope_sin", 1, m.seq, 1, hd)
		} else {
			m.cos, m.sin = m.RopeTables("rope", m.cfg.RopeInvFreq(), m.seq, hd)
		}
	}
	return m.cos, m.sin
}

// attnMask returns the additive mask over keys keys: causal without a cache, an input that
// StepInputs fills with one.
func (m *builder) attnMask(keys int) *mlpackage.Var {
	if m.mask == nil {
		if m.opts.Cache > 0 {
			m.mask = m.Input("mask", 1, 1, m.seq, keys)
		} else {
			m.mask = m.CausalMask("mask", m.seq, 0)
		}
	}
	return m.mask
}

// qkv is layer i's queries (1, heads, seq, head_dim) and the step's keys and values (1, kv heads,
// seq, head_dim): the queries and keys normed per head (q_norm, k_norm) and turned by RoPE; for
// Qwen2, with the projections' biases and no norms.
func (m *builder) qkv(i int, h *mlpackage.Var) (q, k, v *mlpackage.Var) {
	c := m.cfg
	p := layerPrefix(i) + "self_attn."
	hd := c.HeadDim
	heads := func(name string, n int) *mlpackage.Var {
		var t *mlpackage.Var
		if c.qwen2 {
			t = m.LinearBias(h, p+name+"_proj.weight", p+name+"_proj.bias", "", n*hd)
		} else {
			t = m.Linear(h, p+name+"_proj.weight", "", n*hd)
		}
		return m.SplitHeads(t, n, hd)
	}
	toHeads := m.ToHeads
	cos, sin := m.ropeTables()
	if c.qwen2 { // Qwen2Attention: the projections with their biases, no norms over the heads
		q = toHeads(m.ApplyRope(heads("q", c.NumHeads), cos, sin))
		k = toHeads(m.ApplyRope(heads("k", c.NumKVHeads), cos, sin))
	} else {
		q = toHeads(m.ApplyRope(m.norm(heads("q", c.NumHeads), p+"q_norm.weight", hd), cos, sin))
		k = toHeads(m.ApplyRope(m.norm(heads("k", c.NumKVHeads), p+"k_norm.weight", hd), cos, sin))
	}
	v = toHeads(heads("v", c.NumKVHeads))
	return q, k, v
}

// attention is Qwen3Attention: queries, keys and values, the cached keys and values before the
// step's with a cache, grouped causal attention scaled by 1/sqrt(head_dim), and o_proj.
func (m *builder) attention(i int, h *mlpackage.Var) *mlpackage.Var {
	q, k, v := m.qkv(i, h)
	keys := m.seq
	if t := m.opts.Cache; t > 0 {
		keys += t
		k, v = m.AppendKV(i, k, v, t)
	}
	o := m.SDPAGrouped(q, k, v, m.cfg.scoreScale(), func() *mlpackage.Var { return m.attnMask(keys) })
	return m.Linear(m.FromHeads(o), layerPrefix(i)+"self_attn.o_proj.weight", "", m.d)
}
