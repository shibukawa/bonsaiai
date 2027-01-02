package ggml

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/dl"
)

// Prec is ggml's enum ggml_prec.
type Prec int32

// PrecF32 asks for f32 accumulation.
const PrecF32 Prec = 10

// Rope modes (GGML_ROPE_TYPE_*).
const (
	// RopeNeoX rotates the halves of a head (GPT-NeoX's, LFM3's).
	RopeNeoX = 2
	// RopeIMRoPE is interleaved multi-section rope (Qwen3.5's).
	RopeIMRoPE = 40
	// RopeMRoPE is multi-section rope: the halves of a head (NeoX's pairs), each section of pairs
	// turned by its own position (Qwen2-VL's).
	RopeMRoPE = 8
)

// ops are the graph operations of ggml-base the models use (ggml.h at the pinned commit).
type ops struct {
	newTensor1D    func(Context, Type, int64) Tensor
	newTensor3D    func(Context, Type, int64, int64, int64) Tensor
	newTensor4D    func(Context, Type, int64, int64, int64, int64) Tensor
	newGraphCustom func(Context, uintptr, bool) Graph
	graphOverheadN func(uintptr, bool) uintptr
	setInput       func(Tensor)
	setOutput      func(Tensor)
	setName        func(Tensor, string) Tensor

	getRows      func(Context, Tensor, Tensor) Tensor
	rmsNorm      func(Context, Tensor, float32) Tensor
	mul          func(Context, Tensor, Tensor) Tensor
	add          func(Context, Tensor, Tensor) Tensor
	scale        func(Context, Tensor, float32) Tensor
	scaleBias    func(Context, Tensor, float32, float32) Tensor
	view1D       func(Context, Tensor, int64, uintptr) Tensor
	view2D       func(Context, Tensor, int64, int64, uintptr, uintptr) Tensor
	view3D       func(Context, Tensor, int64, int64, int64, uintptr, uintptr, uintptr) Tensor
	view4D       func(Context, Tensor, int64, int64, int64, int64, uintptr, uintptr, uintptr, uintptr) Tensor
	reshape2D    func(Context, Tensor, int64, int64) Tensor
	reshape3D    func(Context, Tensor, int64, int64, int64) Tensor
	reshape4D    func(Context, Tensor, int64, int64, int64, int64) Tensor
	cont         func(Context, Tensor) Tensor
	cont2D       func(Context, Tensor, int64, int64) Tensor
	cont4D       func(Context, Tensor, int64, int64, int64, int64) Tensor
	concat       func(Context, Tensor, Tensor, int32) Tensor
	pad          func(Context, Tensor, int32, int32, int32, int32) Tensor
	transpose    func(Context, Tensor) Tensor
	permute      func(Context, Tensor, int32, int32, int32, int32) Tensor
	silu         func(Context, Tensor) Tensor
	sigmoid      func(Context, Tensor) Tensor
	softplus     func(Context, Tensor) Tensor
	swigluSplit  func(Context, Tensor, Tensor) Tensor
	swiglu       func(Context, Tensor) Tensor
	gegluSplit   func(Context, Tensor, Tensor) Tensor
	gelu         func(Context, Tensor) Tensor
	tanh         func(Context, Tensor) Tensor
	conv1d       func(Context, Tensor, Tensor, int32, int32, int32) Tensor
	norm         func(Context, Tensor, float32) Tensor
	cast         func(Context, Tensor, Type) Tensor
	ssmConv      func(Context, Tensor, Tensor) Tensor
	ssmScan      func(Context, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int64) Tensor
	gatedDelta   func(Context, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, bool) Tensor
	ropeMulti    func(Context, Tensor, Tensor, Tensor, int32, *[4]int32, int32, int32, float32, float32, float32, float32, float32, float32) Tensor
	ropeExt      func(Context, Tensor, Tensor, Tensor, int32, int32, int32, float32, float32, float32, float32, float32, float32) Tensor
	flashAttnExt func(Context, Tensor, Tensor, Tensor, Tensor, float32, float32, float32) Tensor
	precSetAcc   func(Tensor, Prec) bool
	setRows      func(Context, Tensor, Tensor, Tensor) Tensor
	cpy          func(Context, Tensor, Tensor) Tensor
	supportsOp   func(Backend, Tensor) bool
	rowSize      func(Type, int64) uintptr
	defaultBuft  func(Backend) uintptr
	gallocrNew   func(uintptr) uintptr
	gallocrFree  func(uintptr)
	gallocrAlloc func(uintptr, Graph) bool
	setUsage     func(Buffer, int32)
	schedNew     func(*Backend, uintptr, int32, uintptr, bool, bool) uintptr
	schedFree    func(uintptr)
	schedReset   func(uintptr)
	schedAlloc   func(uintptr, Graph) bool
	schedReserve func(uintptr, Graph) bool
	schedCompute func(uintptr, Graph) Status
	schedSplits  func(uintptr) int32
	schedBufSize func(uintptr, Backend) uintptr
	graphNodes   func(Graph) int32
	bufferClear  func(Buffer, uint8)
	tensorCopy   func(Tensor, Tensor)

	mulMatID    func(Context, Tensor, Tensor, Tensor) Tensor
	addID       func(Context, Tensor, Tensor, Tensor) Tensor
	argsortTopK func(Context, Tensor, int32) Tensor
	softMax     func(Context, Tensor) Tensor
	softMaxExt  func(Context, Tensor, Tensor, float32, float32) Tensor
	swigluOAI   func(Context, Tensor, Tensor, float32, float32) Tensor
	faSetSinks  func(Tensor, Tensor)
	conv2dDir   func(Context, Tensor, Tensor, int32, int32, int32, int32, int32, int32) Tensor
	conv2dDwDir func(Context, Tensor, Tensor, int32, int32, int32, int32, int32, int32) Tensor
	geluErf     func(Context, Tensor) Tensor
	relu        func(Context, Tensor) Tensor
	abs         func(Context, Tensor) Tensor
	sqrt        func(Context, Tensor) Tensor
	clamp       func(Context, Tensor, float32, float32) Tensor
	div         func(Context, Tensor, Tensor) Tensor
	sumRows     func(Context, Tensor) Tensor
	repeat      func(Context, Tensor, Tensor) Tensor
	hcPreGated  func(Context, Tensor, Tensor, float32) Tensor
	hcPost      func(Context, Tensor, Tensor, Tensor, Tensor) Tensor
	lightning   func(Context, Tensor, Tensor, Tensor, Tensor) Tensor
	topK        func(Context, Tensor, int32) Tensor
	topKMask    func(Context, Tensor, Tensor, Tensor, Tensor, Tensor) Tensor
}

func (o *ops) bind(base *dl.Library) error {
	binds := []struct {
		fptr any
		name string
	}{
		{&o.newTensor1D, "ggml_new_tensor_1d"},
		{&o.newTensor3D, "ggml_new_tensor_3d"},
		{&o.newTensor4D, "ggml_new_tensor_4d"},
		{&o.newGraphCustom, "ggml_new_graph_custom"},
		{&o.graphOverheadN, "ggml_graph_overhead_custom"},
		{&o.setInput, "ggml_set_input"},
		{&o.setOutput, "ggml_set_output"},
		{&o.setName, "ggml_set_name"},
		{&o.getRows, "ggml_get_rows"},
		{&o.rmsNorm, "ggml_rms_norm"},
		{&o.mul, "ggml_mul"},
		{&o.add, "ggml_add"},
		{&o.scale, "ggml_scale"},
		{&o.scaleBias, "ggml_scale_bias"},
		{&o.view1D, "ggml_view_1d"},
		{&o.view2D, "ggml_view_2d"},
		{&o.view3D, "ggml_view_3d"},
		{&o.view4D, "ggml_view_4d"},
		{&o.reshape2D, "ggml_reshape_2d"},
		{&o.reshape3D, "ggml_reshape_3d"},
		{&o.reshape4D, "ggml_reshape_4d"},
		{&o.cont, "ggml_cont"},
		{&o.cont2D, "ggml_cont_2d"},
		{&o.cont4D, "ggml_cont_4d"},
		{&o.concat, "ggml_concat"},
		{&o.pad, "ggml_pad"},
		{&o.transpose, "ggml_transpose"},
		{&o.permute, "ggml_permute"},
		{&o.silu, "ggml_silu"},
		{&o.sigmoid, "ggml_sigmoid"},
		{&o.softplus, "ggml_softplus"},
		{&o.swigluSplit, "ggml_swiglu_split"},
		{&o.swiglu, "ggml_swiglu"},
		{&o.gegluSplit, "ggml_geglu_split"},
		{&o.gelu, "ggml_gelu"},
		{&o.tanh, "ggml_tanh"},
		{&o.conv1d, "ggml_conv_1d"},
		{&o.norm, "ggml_norm"},
		{&o.cast, "ggml_cast"},
		{&o.ssmConv, "ggml_ssm_conv"},
		{&o.ssmScan, "ggml_ssm_scan"},
		{&o.gatedDelta, "ggml_gated_delta_net_ext"},
		{&o.ropeMulti, "ggml_rope_multi"},
		{&o.ropeExt, "ggml_rope_ext"},
		{&o.flashAttnExt, "ggml_flash_attn_ext"},
		{&o.precSetAcc, "ggml_prec_set_acc"},
		{&o.setRows, "ggml_set_rows"},
		{&o.cpy, "ggml_cpy"},
		{&o.supportsOp, "ggml_backend_supports_op"},
		{&o.rowSize, "ggml_row_size"},
		{&o.defaultBuft, "ggml_backend_get_default_buffer_type"},
		{&o.gallocrNew, "ggml_gallocr_new"},
		{&o.gallocrFree, "ggml_gallocr_free"},
		{&o.gallocrAlloc, "ggml_gallocr_alloc_graph"},
		{&o.setUsage, "ggml_backend_buffer_set_usage"},
		{&o.schedNew, "ggml_backend_sched_new"},
		{&o.schedFree, "ggml_backend_sched_free"},
		{&o.schedReset, "ggml_backend_sched_reset"},
		{&o.schedAlloc, "ggml_backend_sched_alloc_graph"},
		{&o.schedReserve, "ggml_backend_sched_reserve"},
		{&o.schedCompute, "ggml_backend_sched_graph_compute"},
		{&o.schedSplits, "ggml_backend_sched_get_n_splits"},
		{&o.schedBufSize, "ggml_backend_sched_get_buffer_size"},
		{&o.graphNodes, "ggml_graph_n_nodes"},
		{&o.bufferClear, "ggml_backend_buffer_clear"},
		{&o.tensorCopy, "ggml_backend_tensor_copy"},
		{&o.mulMatID, "ggml_mul_mat_id"},
		{&o.addID, "ggml_add_id"},
		{&o.argsortTopK, "ggml_argsort_top_k"},
		{&o.softMax, "ggml_soft_max"},
		{&o.softMaxExt, "ggml_soft_max_ext"},
		{&o.swigluOAI, "ggml_swiglu_oai"},
		{&o.faSetSinks, "ggml_flash_attn_ext_set_sinks"},
		{&o.conv2dDir, "ggml_conv_2d_direct"},
		{&o.conv2dDwDir, "ggml_conv_2d_dw_direct"},
		{&o.geluErf, "ggml_gelu_erf"},
		{&o.relu, "ggml_relu"},
		{&o.abs, "ggml_abs"},
		{&o.sqrt, "ggml_sqrt"},
		{&o.clamp, "ggml_clamp"},
		{&o.div, "ggml_div"},
		{&o.sumRows, "ggml_sum_rows"},
		{&o.repeat, "ggml_repeat"},
		{&o.hcPreGated, "ggml_dsv4_hc_pre_gated"},
		{&o.hcPost, "ggml_dsv4_hc_post"},
		{&o.lightning, "ggml_lightning_indexer"},
		{&o.topK, "ggml_top_k"},
		{&o.topKMask, "ggml_top_k_mask"},
	}
	for _, b := range binds {
		if err := base.Bind(b.fptr, b.name); err != nil {
			return fmt.Errorf("ggml: %w", err)
		}
	}
	return nil
}

// Ctx builds a graph's tensors in one context. Its methods are the ops of ggml.h of the same
// names; shapes are given innermost first, as ggml's are.
type Ctx struct {
	L *Lib
	C Context
	// MatPrec, when set, is the accumulation every MulMat and MulMatID of the context asks for
	// (ggml_prec_set_acc). PrecF32 keeps ggml-hexagon's matrix products of more than 4 rows off
	// its W8A8 kernels (int8 activations): its FP16 HMX kernels, closer and faster for a few rows.
	MatPrec Prec
}

// NewCtx makes a context for up to tensors tensors and one graph of up to nodes nodes.
func (l *Lib) NewCtx(tensors, nodes int) (*Ctx, error) {
	p := initParams{memSize: uintptr(tensors+nodes)*l.tensorOverhead() + l.graphOverheadN(uintptr(nodes), false), noAlloc: true}
	c := l.init(&p)
	if c == 0 {
		return nil, fmt.Errorf("ggml: ggml_init failed")
	}
	return &Ctx{L: l, C: c}, nil
}

// Free frees the context and its tensors' metadata.
func (c *Ctx) Free() { c.L.free(c.C) }

func (c *Ctx) New1D(t Type, n0 int64) Tensor         { return c.L.newTensor1D(c.C, t, n0) }
func (c *Ctx) New2D(t Type, n0, n1 int64) Tensor     { return c.L.newTensor2D(c.C, t, n0, n1) }
func (c *Ctx) New3D(t Type, n0, n1, n2 int64) Tensor { return c.L.newTensor3D(c.C, t, n0, n1, n2) }
func (c *Ctx) New4D(t Type, n0, n1, n2, n3 int64) Tensor {
	return c.L.newTensor4D(c.C, t, n0, n1, n2, n3)
}
func (c *Ctx) Input(t Tensor) Tensor                { c.L.setInput(t); return t }
func (c *Ctx) Output(t Tensor) Tensor               { c.L.setOutput(t); return t }
func (c *Ctx) Name(t Tensor, name string) Tensor    { return c.L.setName(t, name) }
func (c *Ctx) GetRows(a, idx Tensor) Tensor         { return c.L.getRows(c.C, a, idx) }
func (c *Ctx) RMSNorm(a Tensor, eps float32) Tensor { return c.L.rmsNorm(c.C, a, eps) }
func (c *Ctx) Mul(a, b Tensor) Tensor               { return c.L.mul(c.C, a, b) }
func (c *Ctx) Add(a, b Tensor) Tensor               { return c.L.add(c.C, a, b) }
func (c *Ctx) Scale(a Tensor, s float32) Tensor     { return c.L.scale(c.C, a, s) }

// ScaleBias is ggml_scale_bias: a times s, plus b.
func (c *Ctx) ScaleBias(a Tensor, s, b float32) Tensor { return c.L.scaleBias(c.C, a, s, b) }
func (c *Ctx) MulMat(a, b Tensor) Tensor {
	t := c.L.mulMat(c.C, a, b)
	if c.MatPrec != 0 {
		c.L.precSetAcc(t, c.MatPrec)
	}
	return t
}
func (c *Ctx) View1D(a Tensor, n0 int64, off uintptr) Tensor { return c.L.view1D(c.C, a, n0, off) }
func (c *Ctx) View2D(a Tensor, n0, n1 int64, nb1, off uintptr) Tensor {
	return c.L.view2D(c.C, a, n0, n1, nb1, off)
}
func (c *Ctx) View3D(a Tensor, n0, n1, n2 int64, nb1, nb2, off uintptr) Tensor {
	return c.L.view3D(c.C, a, n0, n1, n2, nb1, nb2, off)
}
func (c *Ctx) View4D(a Tensor, n0, n1, n2, n3 int64, nb1, nb2, nb3, off uintptr) Tensor {
	return c.L.view4D(c.C, a, n0, n1, n2, n3, nb1, nb2, nb3, off)
}
func (c *Ctx) Reshape2D(a Tensor, n0, n1 int64) Tensor     { return c.L.reshape2D(c.C, a, n0, n1) }
func (c *Ctx) Reshape3D(a Tensor, n0, n1, n2 int64) Tensor { return c.L.reshape3D(c.C, a, n0, n1, n2) }
func (c *Ctx) Reshape4D(a Tensor, n0, n1, n2, n3 int64) Tensor {
	return c.L.reshape4D(c.C, a, n0, n1, n2, n3)
}
func (c *Ctx) Cont(a Tensor) Tensor                 { return c.L.cont(c.C, a) }
func (c *Ctx) Cont2D(a Tensor, n0, n1 int64) Tensor { return c.L.cont2D(c.C, a, n0, n1) }
func (c *Ctx) Cont4D(a Tensor, n0, n1, n2, n3 int64) Tensor {
	return c.L.cont4D(c.C, a, n0, n1, n2, n3)
}
func (c *Ctx) Concat(a, b Tensor, dim int) Tensor { return c.L.concat(c.C, a, b, int32(dim)) }

// Pad appends p0 zeros to a's rows (and p1, p2, p3 to its other dimensions).
func (c *Ctx) Pad(a Tensor, p0, p1, p2, p3 int) Tensor {
	return c.L.pad(c.C, a, int32(p0), int32(p1), int32(p2), int32(p3))
}
func (c *Ctx) Transpose(a Tensor) Tensor { return c.L.transpose(c.C, a) }
func (c *Ctx) Permute(a Tensor, a0, a1, a2, a3 int) Tensor {
	return c.L.permute(c.C, a, int32(a0), int32(a1), int32(a2), int32(a3))
}
func (c *Ctx) SiLU(a Tensor) Tensor          { return c.L.silu(c.C, a) }
func (c *Ctx) Sigmoid(a Tensor) Tensor       { return c.L.sigmoid(c.C, a) }
func (c *Ctx) Softplus(a Tensor) Tensor      { return c.L.softplus(c.C, a) }
func (c *Ctx) SwiGLU(gate, up Tensor) Tensor { return c.L.swigluSplit(c.C, gate, up) }

// GeGLU is ggml_geglu_split: gelu(gate) * up (GELU's tanh approximation).
func (c *Ctx) GeGLU(gate, up Tensor) Tensor { return c.L.gegluSplit(c.C, gate, up) }

// GELU is ggml_gelu (the tanh approximation).
func (c *Ctx) GELU(a Tensor) Tensor { return c.L.gelu(c.C, a) }

// Conv1D is ggml_conv_1d: kernel (K, IC, OC) over data (L, IC), out (OL, OC); stride s,
// padding p, dilation d.
func (c *Ctx) Conv1D(kernel, data Tensor, s, p, d int) Tensor {
	return c.L.conv1d(c.C, kernel, data, int32(s), int32(p), int32(d))
}

// Norm is ggml_norm: each row less its mean, over its standard deviation (LayerNorm without its
// weight and bias).
func (c *Ctx) Norm(a Tensor, eps float32) Tensor { return c.L.norm(c.C, a, eps) }

// Cast is ggml_cast: a's values as type t.
func (c *Ctx) Cast(a Tensor, t Type) Tensor { return c.L.cast(c.C, a, t) }

// Tanh is ggml_tanh.
func (c *Ctx) Tanh(a Tensor) Tensor { return c.L.tanh(c.C, a) }

// SwiGLUHalves is ggml_swiglu: a's rows' first halves the gate, their second halves the up.
func (c *Ctx) SwiGLUHalves(a Tensor) Tensor        { return c.L.swiglu(c.C, a) }
func (c *Ctx) SSMConv(sx, kernel Tensor) Tensor    { return c.L.ssmConv(c.C, sx, kernel) }
func (c *Ctx) SetRows(dst, src, idx Tensor) Tensor { return c.L.setRows(c.C, dst, src, idx) }
func (c *Ctx) Cpy(src, dst Tensor) Tensor          { return c.L.cpy(c.C, src, dst) }

// GatedDeltaNet is ggml_gated_delta_net_ext without replay: the output packs the attention
// result followed by the final state.
func (c *Ctx) GatedDeltaNet(q, k, v, g, beta, state Tensor) Tensor {
	return c.L.gatedDelta(c.C, q, k, v, g, beta, state, nil, nil, nil, nil, false)
}

// GatedDeltaNetReplay is ggml_gated_delta_net_ext with pending rows (llama.cpp's rs_replay).
func (c *Ctx) GatedDeltaNetReplay(q, k, v, g, beta, state, pendK, pendV, pendGB, nRep Tensor, keep bool) Tensor {
	return c.L.gatedDelta(c.C, q, k, v, g, beta, state, pendK, pendV, pendGB, nRep, keep)
}

// Rope is the rope of a model's parameters (llama.cpp's llama_rope_params).
type Rope struct {
	Dims       int
	Sections   [4]int32
	Mode       int
	CtxOrig    int
	FreqBase   float32
	FreqScale  float32
	ExtFactor  float32
	AttnFactor float32
	BetaFast   float32
	BetaSlow   float32
}

// RopeMulti is ggml_rope_multi (pos: I32 of 4 positions a row, section-major).
func (c *Ctx) RopeMulti(a, pos Tensor, r *Rope) Tensor {
	s := r.Sections
	return c.L.ropeMulti(c.C, a, pos, nil, int32(r.Dims), &s, int32(r.Mode), int32(r.CtxOrig),
		r.FreqBase, r.FreqScale, r.ExtFactor, r.AttnFactor, r.BetaFast, r.BetaSlow)
}

// RopeMultiFactors is RopeMulti with factors dividing each pair's frequency (F32 of Dims/2):
// FLUX's rope of four axes, each its frequencies from 1, as sections of one head (RopeMRoPE).
func (c *Ctx) RopeMultiFactors(a, pos, factors Tensor, r *Rope) Tensor {
	s := r.Sections
	return c.L.ropeMulti(c.C, a, pos, factors, int32(r.Dims), &s, int32(r.Mode), int32(r.CtxOrig),
		r.FreqBase, r.FreqScale, r.ExtFactor, r.AttnFactor, r.BetaFast, r.BetaSlow)
}

// RopeExt is ggml_rope_ext (pos: I32, a position a row); factors divide each pair's frequency
// (F32 of Dims/2; 0 for none).
func (c *Ctx) RopeExt(a, pos, factors Tensor, r *Rope) Tensor {
	return c.L.ropeExt(c.C, a, pos, factors, int32(r.Dims), int32(r.Mode), int32(r.CtxOrig),
		r.FreqBase, r.FreqScale, r.ExtFactor, r.AttnFactor, r.BetaFast, r.BetaSlow)
}

// FlashAttn is ggml_flash_attn_ext with f32 accumulation (llama.cpp's build_attn_mha).
func (c *Ctx) FlashAttn(q, k, v, mask Tensor, scale float32) Tensor {
	t := c.L.flashAttnExt(c.C, q, k, v, mask, scale, 0, 0)
	c.L.precSetAcc(t, PrecF32)
	return t
}

// FlashAttnSinks is FlashAttn with a learned sink a head (F32, ggml_flash_attn_ext_set_sinks):
// gpt-oss's attention sinks, a logit each head's softmax counts that adds no value.
func (c *Ctx) FlashAttnSinks(q, k, v, mask, sinks Tensor, scale float32) Tensor {
	t := c.FlashAttn(q, k, v, mask, scale)
	c.L.faSetSinks(t, sinks)
	return t
}

// MulMatID is ggml_mul_mat_id: as (a stack of matrices, one an expert) times b's rows, each
// row's matrices those of its ids (I32, ids.Ne[0] a row).
func (c *Ctx) MulMatID(as, b, ids Tensor) Tensor {
	t := c.L.mulMatID(c.C, as, b, ids)
	if c.MatPrec != 0 {
		c.L.precSetAcc(t, c.MatPrec)
	}
	return t
}

// AddID is ggml_add_id: a plus the rows of b its ids pick (each expert's bias).
func (c *Ctx) AddID(a, b, ids Tensor) Tensor { return c.L.addID(c.C, a, b, ids) }

// ArgsortTopK is ggml_argsort_top_k: each row's k largest values' indices (I32), largest first.
func (c *Ctx) ArgsortTopK(a Tensor, k int) Tensor { return c.L.argsortTopK(c.C, a, int32(k)) }

// SoftMax is ggml_soft_max over each row.
func (c *Ctx) SoftMax(a Tensor) Tensor { return c.L.softMax(c.C, a) }

// SoftMaxExt is ggml_soft_max_ext: the softmax of each row of a times scale plus mask (nil for
// none; no ALiBi).
func (c *Ctx) SoftMaxExt(a, mask Tensor, scale float32) Tensor {
	return c.L.softMaxExt(c.C, a, mask, scale, 0)
}

// SwiGLUOAI is ggml_swiglu_oai: gpt-oss's gate (clamped above at limit) times its sigmoid of alpha
// times it, times up clamped to ±limit, plus 1.
func (c *Ctx) SwiGLUOAI(gate, up Tensor, alpha, limit float32) Tensor {
	return c.L.swigluOAI(c.C, gate, up, alpha, limit)
}

// Conv2DDirect is ggml_conv_2d_direct: kernel [KW, KH, IC, OC] over data [W, H, C, N].
func (c *Ctx) Conv2DDirect(kernel, data Tensor, s0, s1, p0, p1, d0, d1 int) Tensor {
	return c.L.conv2dDir(c.C, kernel, data, int32(s0), int32(s1), int32(p0), int32(p1), int32(d0), int32(d1))
}

// Conv2DDwDirect is ggml_conv_2d_dw_direct: a depthwise kernel [KW, KH, 1, C] over data [W, H, C, N].
func (c *Ctx) Conv2DDwDirect(kernel, data Tensor, s0, s1, p0, p1, d0, d1 int) Tensor {
	return c.L.conv2dDwDir(c.C, kernel, data, int32(s0), int32(s1), int32(p0), int32(p1), int32(d0), int32(d1))
}

// GELUErf is ggml_gelu_erf: the exact GELU (torch's default).
func (c *Ctx) GELUErf(a Tensor) Tensor { return c.L.geluErf(c.C, a) }

// ReLU is ggml_relu.
func (c *Ctx) ReLU(a Tensor) Tensor { return c.L.relu(c.C, a) }

// Abs is ggml_abs.
func (c *Ctx) Abs(a Tensor) Tensor { return c.L.abs(c.C, a) }

// Sqrt is ggml_sqrt.
func (c *Ctx) Sqrt(a Tensor) Tensor { return c.L.sqrt(c.C, a) }

// Clamp is ggml_clamp: a within [lo, hi].
func (c *Ctx) Clamp(a Tensor, lo, hi float32) Tensor { return c.L.clamp(c.C, a, lo, hi) }

// Div is ggml_div: a over b (b broadcast to a's shape).
func (c *Ctx) Div(a, b Tensor) Tensor { return c.L.div(c.C, a, b) }

// SumRows is ggml_sum_rows: each row's sum (ne[0] becomes 1).
func (c *Ctx) SumRows(a Tensor) Tensor { return c.L.sumRows(c.C, a) }

// Repeat is ggml_repeat: a tiled to b's shape.
func (c *Ctx) Repeat(a, b Tensor) Tensor { return c.L.repeat(c.C, a, b) }

// HCPreGated is ggml_dsv4_hc_pre_gated, a mix of hyper-connection streams: x and gate [E, hc,
// rows] to [E, rows], scale times the sum over the streams of x times sigmoid(gate).
func (c *Ctx) HCPreGated(x, gate Tensor, scale float32) Tensor {
	return c.L.hcPreGated(c.C, x, gate, scale)
}

// HCPost is ggml_dsv4_hc_post with comb nil (each stream its own): x [E, rows] times post [hc,
// rows] added to each stream of residual [E, hc, rows].
func (c *Ctx) HCPost(x, residual, post Tensor) Tensor {
	return c.L.hcPost(c.C, x, residual, post, nil)
}

// Graph makes a graph of up to nodes nodes with the outputs given.
func (c *Ctx) Graph(nodes int, outs ...Tensor) Graph {
	g := c.L.newGraphCustom(c.C, uintptr(nodes), false)
	for _, t := range outs {
		c.L.buildForward(g, t)
	}
	return g
}

// Expand adds t and what it depends on to g (side effects such as cache writes).
func (c *Ctx) Expand(g Graph, t Tensor) { c.L.buildForward(g, t) }

// Alloc places the context's tensors in one buffer of the backend.
func (c *Ctx) Alloc(b Backend) (Buffer, error) { return c.L.Alloc(c.C, b) }

// Supports reports whether a backend runs the op of t itself.
func (l *Lib) Supports(b Backend, t Tensor) bool { return l.supportsOp(b, t) }

// RowSize is the bytes of n elements of type t.
func (l *Lib) RowSize(t Type, n int64) uintptr { return l.rowSize(t, n) }

// Allocator places graphs' intermediate tensors in a backend's buffer, reused graph to graph
// (ggml_gallocr).
type Allocator struct {
	l *Lib
	g uintptr
}

// NewAllocator makes an allocator on a backend's default buffer type.
func (l *Lib) NewAllocator(b Backend) *Allocator {
	return &Allocator{l: l, g: l.gallocrNew(l.defaultBuft(b))}
}

// Alloc places g's tensors that have no buffer yet.
func (a *Allocator) Alloc(g Graph) error {
	if !a.l.gallocrAlloc(a.g, g) {
		return fmt.Errorf("ggml: allocating the graph failed")
	}
	return nil
}

// Free frees the allocator and its buffer.
func (a *Allocator) Free() { a.l.gallocrFree(a.g) }

// MarkWeights marks a buffer as holding weights (GGML_BACKEND_BUFFER_USAGE_WEIGHTS): the
// scheduler runs the ops that read them on the buffer's backend, and backends may repack them.
func (l *Lib) MarkWeights(b Buffer) { l.setUsage(b, 1) }

// Nodes is a graph's node count.
func (l *Lib) Nodes(g Graph) int { return int(l.graphNodes(g)) }

// Scheduler runs graphs through ggml_backend_sched, as llama.cpp does: it assigns ops to the
// backends (the first that holds an op's weights and runs it, the CPU last), allocates the
// intermediates and calls each backend's graph_optimize (Hexagon's repacks the weights for its
// tiles and reorders nodes to fuse them), which ggml_backend_graph_compute alone does not.
type Scheduler struct {
	l *Lib
	s uintptr
}

// NewScheduler makes a scheduler over backends (the CPU's last) for graphs of up to nodes nodes.
func (l *Lib) NewScheduler(backends []Backend, nodes int) (*Scheduler, error) {
	s := l.schedNew(&backends[0], 0, int32(len(backends)), uintptr(nodes), false, false)
	if s == 0 {
		return nil, fmt.Errorf("ggml: ggml_backend_sched_new failed")
	}
	return &Scheduler{l: l, s: s}, nil
}

// Run allocates g's intermediates (the inputs too) and calls set to fill the inputs, then
// computes g.
func (s *Scheduler) Run(g Graph, set func()) error {
	s.l.schedReset(s.s)
	if !s.l.schedAlloc(s.s, g) {
		return fmt.Errorf("ggml: scheduling the graph failed")
	}
	set()
	if st := s.l.schedCompute(s.s, g); st != 0 {
		return fmt.Errorf("ggml: graph compute: status %d", st)
	}
	return nil
}

// Alloc assigns and allocates g (after a reset): a graph allocated last can then be computed
// again with new inputs without it.
func (s *Scheduler) Alloc(g Graph) error {
	s.l.schedReset(s.s)
	if !s.l.schedAlloc(s.s, g) {
		return fmt.Errorf("ggml: scheduling the graph failed")
	}
	return nil
}

// Reserve sizes the scheduler's buffers for g (the largest graph to come), so that graphs no
// larger allocate in them without growing them.
func (s *Scheduler) Reserve(g Graph) error {
	if !s.l.schedReserve(s.s, g) {
		return fmt.Errorf("ggml: reserving the buffers of a graph failed")
	}
	return nil
}

// BufferSize is the bytes of the scheduler's compute buffer on be.
func (s *Scheduler) BufferSize(be Backend) int64 { return int64(s.l.schedBufSize(s.s, be)) }

// Compute computes the graph allocated last.
func (s *Scheduler) Compute(g Graph) error {
	if st := s.l.schedCompute(s.s, g); st != 0 {
		return fmt.Errorf("ggml: graph compute: status %d", st)
	}
	return nil
}

// Splits is the last graph's parts by backend.
func (s *Scheduler) Splits() int { return int(s.l.schedSplits(s.s)) }

// Free frees the scheduler and its buffers.
func (s *Scheduler) Free() { s.l.schedFree(s.s) }

// ClearBuffer sets every byte of a buffer to v.
func (l *Lib) ClearBuffer(b Buffer, v uint8) { l.bufferClear(b, v) }

// Copy copies a tensor's data into another of the same size (within or across buffers).
func (l *Lib) Copy(src, dst Tensor) { l.tensorCopy(src, dst) }

// LightningIndexer is ggml_lightning_indexer, a sparse attention's scores of its blocks: q
// [D, heads, rows], k [D, 1, blocks], weights [heads, rows] (prescaled), mask [blocks, rows] f16;
// [blocks, rows], each the sum over the heads of weight times relu(q·k), plus the mask.
func (c *Ctx) LightningIndexer(q, k, weights, mask Tensor) Tensor {
	return c.L.lightning(c.C, q, k, weights, mask)
}

// TopK is ggml_top_k: the indices (I32) of each row's k largest values, in no order.
func (c *Ctx) TopK(a Tensor, k int) Tensor { return c.L.topK(c.C, a, int32(k)) }

// TopKMask is ggml_top_k_mask, an attention mask of picks: mask [cells, rows] (broadcast) where a
// cell belongs to a live pick of the row (top [n, rows] of score [picks, rows], live above -inf;
// blocks [members, picks] each pick's cells) or to extra [n, rows] (cells kept without a pick),
// -inf elsewhere; cells out of range skipped.
func (c *Ctx) TopKMask(mask, top, score, blocks, extra Tensor) Tensor {
	return c.L.topKMask(c.C, mask, top, score, blocks, extra)
}

// SSMScan is Mamba's selective scan (ggml_ssm_scan, one state a sequence: K 1): the states s
// [d_state, head_dim, n_head, slots] at ids, the inputs x [head_dim, n_head, tokens, seqs], dt
// [n_head, tokens, seqs] before its softplus, A [1, n_head] (Mamba-2's) or [d_state, n_head], B and C
// [d_state, groups, tokens, seqs] (head h's group h/(n_head/groups)). The result is y (x's values)
// and then the new states, flat.
func (c *Ctx) SSMScan(s, x, dt, a, b, cc, ids Tensor) Tensor {
	return c.L.ssmScan(c.C, s, x, dt, a, b, cc, ids, 1)
}
