//go:build arm64 || amd64

package qnnlower

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/milspec"
	"github.com/shibukawa/bonsaiai/internal/qnn"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// This file lowers the operations of the image models' programs (internal/imagegen): MIL's
// layer_norm, conv and upsample_nearest_neighbor. MIL's images are NCHW and the HTP's
// convolutions NHWC; a conv or an upsampling takes its input to NHWC and its output back.

// imageOps are the operations only the image models' programs have (ImageRulesVersion).
var imageOps = map[string]bool{"conv": true, "upsample_nearest_neighbor": true, "layer_norm": true, "gelu": true, "silu": true, "tile": true}

func (l *lowerer) str(op *milspec.Operation, key, def string) string {
	c := l.constOf(op, key)
	if c == nil {
		return def
	}
	v := c.GetImmediateValue().GetTensor().GetStrings().GetValues()
	if len(v) != 1 {
		l.fail("%s %s: input %s is not a string", op.GetType(), opName(op), key)
	}
	return v[0]
}

// layerNorm is MIL's layer_norm over the last axis, with gamma and beta (ones and zeros when
// absent), as the HTP's LayerNorm.
func (l *lowerer) layerNorm(op *milspec.Operation, name string, shape []int, emit func(string, []qnn.Param, ...*qnn.Tensor)) {
	x := l.in(op, "x")
	axes := l.ints(op, "axes")
	if l.form == nil && (len(axes) != 1 || axis(axes[0], len(x.shape)) != uint32(len(x.shape)-1)) { // a rowsForm took the last alone
		l.fail("layer_norm %s: axes %v (the last alone)", name, axes)
	}
	n := x.shape[len(x.shape)-1]
	vec := func(key string, v float32) *qnn.Tensor {
		if l.has(op, key) {
			t := l.in(op, key)
			if numel(t.shape) != n {
				l.fail("layer_norm %s: %s of %v", name, key, t.shape)
			}
			if len(t.shape) == 1 {
				return t.t
			}
			r := l.tmp(name+"__"+key, []int{n})
			l.node("Reshape", nil, []*qnn.Tensor{t.t}, r)
			return r
		}
		raw := make([]byte, 2*n)
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint16(raw[2*i:], vecops.F16Bits(v))
		}
		l.n++
		return l.tensor(name+"__"+key, qnn.TensorStatic, []int{n}, raw)
	}
	g, b := vec("gamma", 1), vec("beta", 0)
	p, err := l.g.ParamU32s("axes", name+"__axes", []uint32{uint32(len(x.shape) - 1)})
	l.check(err)
	emit("LayerNorm", []qnn.Param{l.g.ParamF32("epsilon", l.float(op, "epsilon", 1e-5)), p}, x.t, g, b)
}

// nhwc is x (1, C, H, W) transposed to (1, H, W, C).
func (l *lowerer) nhwc(name string, x *value) (*qnn.Tensor, []int) {
	if len(x.shape) != 4 || x.shape[0] != 1 {
		l.fail("%s: input %v is not (1, C, H, W)", name, x.shape)
	}
	sh := []int{1, x.shape[2], x.shape[3], x.shape[1]}
	t := l.tmp(name+"__nhwc", sh)
	p, err := l.g.ParamU32s("perm", name+"__perm_in", []uint32{0, 2, 3, 1})
	l.check(err)
	l.node("Transpose", []qnn.Param{p}, []*qnn.Tensor{x.t}, t)
	return t, sh
}

// nchw makes the output name (shape (1, C, H, W)) of y (1, H, W, C).
func (l *lowerer) nchw(name string, y *qnn.Tensor, shape []int, set func(*qnn.Tensor)) {
	t := l.out(name, shape)
	p, err := l.g.ParamU32s("perm", name+"__perm_out", []uint32{0, 3, 1, 2})
	l.check(err)
	l.node("Transpose", []qnn.Param{p}, []*qnn.Tensor{y}, t)
	set(t)
}

// conv is MIL's 2 D conv with a constant weight (cout, cin/groups, kh, kw) and bias, its padding
// custom, same or valid, as the HTP's Conv2d (NHWC, the filter (kh, kw, cin/groups, cout)).
func (l *lowerer) conv(op *milspec.Operation, name string, shape []int, set func(*qnn.Tensor)) {
	x := l.in(op, "x")
	wc := l.constOf(op, "weight")
	if wc == nil {
		l.fail("conv %s: the weight is not a constant", name)
	}
	raw, ws := l.decode(wc)
	if len(ws) != 4 {
		l.fail("conv %s: weight %v (2 D only)", name, ws)
	}
	cout, cg, kh, kw := ws[0], ws[1], ws[2], ws[3]
	groups := int(l.ints(op, "groups", 1)[0])
	strides := l.ints(op, "strides", 1, 1)
	dil := l.ints(op, "dilations", 1, 1)
	var pad []int64
	switch pt := l.str(op, "pad_type", "valid"); pt {
	case "custom":
		pad = l.ints(op, "pad")
	case "valid":
		pad = []int64{0, 0, 0, 0}
	case "same":
		ph, pw := int64((kh-1)*int(dil[0])), int64((kw-1)*int(dil[1]))
		pad = []int64{ph / 2, ph - ph/2, pw / 2, pw - pw/2}
	default:
		l.fail("conv %s: pad_type %s", name, pt)
	}
	// (cout, cg, kh, kw) -> (kh, kw, cg, cout)
	f := make([]byte, len(raw))
	for o := 0; o < cout; o++ {
		for c := 0; c < cg; c++ {
			for i := 0; i < kh; i++ {
				for j := 0; j < kw; j++ {
					src := ((o*cg+c)*kh+i)*kw + j
					dst := ((i*kw+j)*cg+c)*cout + o
					copy(f[2*dst:2*dst+2], raw[2*src:2*src+2])
				}
			}
		}
	}
	l.n++
	ft := l.tensor(name+"__filter", qnn.TensorStatic, []int{kh, kw, cg, cout}, f)
	in := []*qnn.Tensor{nil, ft}
	if l.has(op, "bias") {
		b := l.in(op, "bias")
		if numel(b.shape) != cout {
			l.fail("conv %s: bias %v", name, b.shape)
		}
		in = append(in, b.t)
	}
	xt, _ := l.nhwc(name, x)
	in[0] = xt
	st, err := l.g.ParamU32s("stride", name+"__stride", []uint32{uint32(strides[0]), uint32(strides[1])})
	l.check(err)
	pd, err := l.g.ParamU32sShaped("pad_amount", name+"__pad", []uint32{2, 2}, []uint32{uint32(pad[0]), uint32(pad[1]), uint32(pad[2]), uint32(pad[3])})
	l.check(err)
	dl, err := l.g.ParamU32s("dilation", name+"__dilation", []uint32{uint32(dil[0]), uint32(dil[1])})
	l.check(err)
	ysh := []int{1, shape[2], shape[3], shape[1]}
	y := l.tmp(name+"__y", ysh)
	typ, params := "Conv2d", []qnn.Param{st, pd, dl, l.g.ParamU32("group", uint32(groups))}
	if groups > 1 && groups == x.shape[1] && cg == 1 && cout == groups {
		typ, params = "DepthWiseConv2d", []qnn.Param{st, pd, dl}
	}
	l.node(typ, params, in, y)
	l.nchw(name, y, shape, set)
}

// upsample is MIL's upsample_nearest_neighbor by whole factors, as the HTP's
// ResizeNearestNeighbor (NHWC).
func (l *lowerer) upsample(op *milspec.Operation, name string, shape []int, set func(*qnn.Tensor)) {
	x := l.in(op, "x")
	xt, _ := l.nhwc(name, x)
	y := l.tmp(name+"__y", []int{1, shape[2], shape[3], shape[1]})
	l.node("ResizeNearestNeighbor", []qnn.Param{l.g.ParamBool("align_corners", false), l.g.ParamBool("half_pixel_centers", false)}, []*qnn.Tensor{xt}, y)
	l.nchw(name, y, shape, set)
}

// gelu is MIL's gelu: EXACT as the HTP's Gelu, TANH_APPROXIMATION as x * sigmoid(2 sqrt(2/pi)
// (x + 0.044715 x^3)), which is 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))). Over (1, 4096,
// 8192) in its rowsForm the HTP's Gelu fused into the linear before it; the tanh form's six
// operations took 90 ms more (TestGeluSpeed).
func (l *lowerer) gelu(op *milspec.Operation, name string, shape []int, emit func(string, []qnn.Param, ...*qnn.Tensor)) {
	x := l.in(op, "x")
	mode := l.str(op, "mode", "EXACT")
	switch {
	case mode == "EXACT" && !l.precise:
		emit("Gelu", nil, x.t)
		return
	case mode == "EXACT":
		// under PreciseActivations the tanh form, nearer the exact GELU than the HTP's Gelu (in
		// LFM3-Audio's encoder's adapter its inputs reach 10.7: Gelu 2.65 % off the CPU's, fp16's
		// own 0.62 %; generally 0.26 % against the tanh form's 0.036 %, TestGeluSpeed)
	case mode != "EXACT" && mode != "TANH_APPROXIMATION":
		l.fail("gelu %s: mode %s", name, mode)
	}
	c := func(v float32) *qnn.Tensor {
		l.n++
		return l.tensor(fmt.Sprintf("%s__c%d", name, l.n), qnn.TensorStatic, ones(len(x.shape)), f16Bytes(v))
	}
	x2 := l.tmp(name+"__x2", x.shape)
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x.t, x.t}, x2)
	// a = x (1 + 0.044715 x^2), then sigmoid(2 sqrt(2/pi) a)
	p := l.tmp(name+"__p", x.shape)
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x2, c(0.044715)}, p)
	p1 := l.tmp(name+"__p1", x.shape)
	l.node("ElementWiseAdd", nil, []*qnn.Tensor{p, c(1)}, p1)
	a := l.tmp(name+"__a", x.shape)
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x.t, p1}, a)
	a2 := l.tmp(name+"__a2", x.shape)
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{a, c(float32(2 * math.Sqrt(2/math.Pi)))}, a2)
	emit("ElementWiseMultiply", nil, x.t, l.sigmoid(name, &value{t: a2, shape: x.shape}))
}
