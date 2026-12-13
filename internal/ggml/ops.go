package ggml

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/dl"
)

// Prec is ggml's enum ggml_prec.
type Prec int32

// PrecF32 asks for f32 accumulation.
const PrecF32 Prec = 10

// RopeIMRoPE is GGML_ROPE_TYPE_IMROPE (interleaved multi-section rope, Qwen3.5's).
const RopeIMRoPE = 40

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
	transpose    func(Context, Tensor) Tensor
	permute      func(Context, Tensor, int32, int32, int32, int32) Tensor
	silu         func(Context, Tensor) Tensor
	sigmoid      func(Context, Tensor) Tensor
	softplus     func(Context, Tensor) Tensor
	swigluSplit  func(Context, Tensor, Tensor) Tensor
	ssmConv      func(Context, Tensor, Tensor) Tensor
	gatedDelta   func(Context, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, bool) Tensor
	ropeMulti    func(Context, Tensor, Tensor, Tensor, int32, *[4]int32, int32, int32, float32, float32, float32, float32, float32, float32) Tensor
	flashAttnExt func(Context, Tensor, Tensor, Tensor, Tensor, float32, float32, float32) Tensor
	precSetAcc   func(Tensor, Prec) bool
	setRows      func(Context, Tensor, Tensor, Tensor) Tensor
	cpy          func(Context, Tensor, Tensor) Tensor
	supportsOp   func(Backend, Tensor) bool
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
		{&o.transpose, "ggml_transpose"},
		{&o.permute, "ggml_permute"},
		{&o.silu, "ggml_silu"},
		{&o.sigmoid, "ggml_sigmoid"},
		{&o.softplus, "ggml_softplus"},
		{&o.swigluSplit, "ggml_swiglu_split"},
		{&o.ssmConv, "ggml_ssm_conv"},
		{&o.gatedDelta, "ggml_gated_delta_net_ext"},
		{&o.ropeMulti, "ggml_rope_multi"},
		{&o.flashAttnExt, "ggml_flash_attn_ext"},
		{&o.precSetAcc, "ggml_prec_set_acc"},
		{&o.setRows, "ggml_set_rows"},
		{&o.cpy, "ggml_cpy"},
		{&o.supportsOp, "ggml_backend_supports_op"},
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
func (c *Ctx) Input(t Tensor) Tensor                         { c.L.setInput(t); return t }
func (c *Ctx) Output(t Tensor) Tensor                        { c.L.setOutput(t); return t }
func (c *Ctx) Name(t Tensor, name string) Tensor             { return c.L.setName(t, name) }
func (c *Ctx) GetRows(a, idx Tensor) Tensor                  { return c.L.getRows(c.C, a, idx) }
func (c *Ctx) RMSNorm(a Tensor, eps float32) Tensor          { return c.L.rmsNorm(c.C, a, eps) }
func (c *Ctx) Mul(a, b Tensor) Tensor                        { return c.L.mul(c.C, a, b) }
func (c *Ctx) Add(a, b Tensor) Tensor                        { return c.L.add(c.C, a, b) }
func (c *Ctx) Scale(a Tensor, s float32) Tensor              { return c.L.scale(c.C, a, s) }
func (c *Ctx) MulMat(a, b Tensor) Tensor                     { return c.L.mulMat(c.C, a, b) }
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
func (c *Ctx) Transpose(a Tensor) Tensor          { return c.L.transpose(c.C, a) }
func (c *Ctx) Permute(a Tensor, a0, a1, a2, a3 int) Tensor {
	return c.L.permute(c.C, a, int32(a0), int32(a1), int32(a2), int32(a3))
}
func (c *Ctx) SiLU(a Tensor) Tensor                { return c.L.silu(c.C, a) }
func (c *Ctx) Sigmoid(a Tensor) Tensor             { return c.L.sigmoid(c.C, a) }
func (c *Ctx) Softplus(a Tensor) Tensor            { return c.L.softplus(c.C, a) }
func (c *Ctx) SwiGLU(gate, up Tensor) Tensor       { return c.L.swigluSplit(c.C, gate, up) }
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

// FlashAttn is ggml_flash_attn_ext with f32 accumulation (llama.cpp's build_attn_mha).
func (c *Ctx) FlashAttn(q, k, v, mask Tensor, scale float32) Tensor {
	t := c.L.flashAttnExt(c.C, q, k, v, mask, scale, 0, 0)
	c.L.precSetAcc(t, PrecF32)
	return t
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
