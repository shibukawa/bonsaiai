//go:build arm64

package qnnlower

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/milspec"
	"github.com/shibukawa/bonsaiai/internal/qnn"
)

// RowsForm, when true, builds the elementwise operations over many rows in four dimensions
// (rowsForm).
var RowsForm = true

// rowsFormRows is the fewest rows an operation is built over as (1, a, b, C): a language model's
// steps (8 rows, its prompt's 128) keep their programs as they were.
const rowsFormRows = 256

// rowsForm is how an operation over values of (1, R, C) runs on the HTP: over (1, a, b, C), a x
// b = R, the values reshaped before and after; a value an operation in the form made is read by
// the next one in the form as it is (formed), not reshaped to (1, R, C) and back: the HTP lays a
// four dimensional tensor out in tiles, and each reshape between the two was a pass of its own
// (a DiT block's norms, modulations and residuals 52 ms, sixteen passes over (1, 4096, 2048)). The HTP's elementwise operations over three
// dimensions with many rows run far slower than over four: a GELU over (1, 4096, 8192) took 366
// ms, over (1, 64, 64, 8192) it fused into the linear before it (27 ms the two); 6 elementwise
// operations of the tanh form 222 ms against 90 (TestGeluSpeed). Anima's DiT runs its norms,
// modulations and residuals over (1, 4096, 2048).
type rowsForm struct{ R, C, a, b int }

// dims is the shape (1, R, C) in the form.
func (f *rowsForm) dims(shape []int) []int { return []int{1, f.a, f.b, shape[2]} }

// rowsFormOps are the MIL operations a rowsForm builds: elementwise, and over the last axis.
var rowsFormOps = map[string]bool{"add": true, "sub": true, "mul": true, "real_div": true, "maximum": true, "minimum": true,
	"exp": true, "sigmoid": true, "sin": true, "cos": true, "tanh": true, "relu": true, "sqrt": true, "abs": true,
	"rsqrt": true, "silu": true, "gelu": true, "layer_norm": true, "softmax": true,
	"reduce_mean": true, "reduce_max": true, "reduce_sum": true}

// rowsForm is the form op (of the MIL output name, shape) is built in, nil for its own shape: its
// output is (1, R, C) of at least rowsFormRows rows, R is a x b with neither under 8, and each of
// its tensor inputs is (1, R or 1, C or 1) or less (broadcast), an axis it takes the last.
func (l *lowerer) rowsForm(op *milspec.Operation, typ, name string, shape []int) *rowsForm {
	if !RowsForm || len(shape) != 3 || shape[0] != 1 || shape[1] < rowsFormRows {
		return nil
	}
	_, rms := l.rms[name]
	_, silu := l.silu[name]
	if !rowsFormOps[typ] && !rms && !silu {
		return nil
	}
	if _, ok := l.taps[name]; ok {
		return nil
	}
	if _, ok := l.mlp[name]; ok {
		return nil
	}
	R, C := shape[1], shape[2]
	f := newRowsForm(R, C)
	if f == nil {
		return nil
	}
	fits := func(sh []int) bool {
		if len(sh) > 3 {
			return false
		}
		for len(sh) < 3 {
			sh = append([]int{1}, sh...)
		}
		return sh[0] == 1 && (sh[1] == R || sh[1] == 1) && (sh[2] == C || sh[2] == 1)
	}
	last := func(key string, def int64) bool {
		v := l.ints(op, key, def)
		return len(v) == 1 && axis(v[0], 3) == 2
	}
	switch {
	case rms:
		return f // RmsNorm over the last axis of x, shape's own
	case silu:
		return f
	case typ == "softmax":
		if !last("axis", -1) {
			return nil
		}
	case typ == "layer_norm" || typ == "reduce_mean" || typ == "reduce_max" || typ == "reduce_sum":
		if !last("axes", 0) {
			return nil
		}
	}
	for key, arg := range op.GetInputs() {
		if len(arg.GetArguments()) != 1 {
			continue
		}
		sh, ok := l.argShape(arg.GetArguments()[0])
		if !ok {
			continue // not a tensor (an axis, a flag, epsilon)
		}
		switch key {
		case "x", "y", "gamma", "beta":
			if !fits(sh) {
				return nil
			}
		}
	}
	return f
}

// argShape is the MIL shape of a tensor an argument binds, false when it is not a tensor of floats.
func (l *lowerer) argShape(b *milspec.Argument_Binding) ([]int, bool) {
	var t *milspec.ValueType
	if n := b.GetName(); n != "" {
		n = l.resolve(n)
		if v, ok := l.vals[n]; ok {
			return v.shape, true
		}
		if c, ok := l.consts[n]; ok {
			t = c.GetType()
		} else if q, ok := l.quant[n]; ok {
			t = q.GetOutputs()[0].GetType()
		} else {
			return nil, false
		}
	} else {
		t = b.GetValue().GetType()
	}
	tt := t.GetTensorType()
	if tt == nil {
		return nil, false
	}
	switch tt.GetDataType() {
	case milspec.DataType_FLOAT16, milspec.DataType_FLOAT32:
		return shapeOf(t), true
	}
	return nil, false
}

// inForm is v as the operation being built reads it: in its rowsForm, (1, R, C) as (1, a, b, C)
// and a broadcast row (1, 1, C) as (1, 1, 1, C); v as it is with none.
func (l *lowerer) inForm(v *value) *value {
	f := l.form
	if f == nil {
		return v
	}
	sh := v.shape
	for len(sh) < 3 {
		sh = append([]int{1}, sh...)
	}
	d := []int{1, 1, 1, sh[2]}
	if sh[1] == f.R {
		d[1], d[2] = f.a, f.b
	}
	if equal(d, v.shape) {
		return v
	}
	if r, ok := l.formed[v.t]; ok && equal(r.shape, d) {
		return r
	}
	t := l.tmp("rows", d)
	l.node("Reshape", nil, []*qnn.Tensor{v.t}, t)
	r := &value{t: t, shape: d}
	l.formed[v.t] = r
	return r
}

// newRowsForm is the rowsForm of (1, R, C): a the largest divisor of R up to its square root,
// nil when that is under 8.
func newRowsForm(R, C int) *rowsForm {
	a := 0
	for d := 8; d*d <= R; d++ {
		if R%d == 0 {
			a = d
		}
	}
	if a == 0 {
		return nil
	}
	return &rowsForm{R: R, C: C, a: a, b: R / a}
}

// NormUnscaled, when true, builds a norm of x divided by its rows' largest magnitude as the norm
// of x (findAbsScaled).
var NormUnscaled = true

// findAbsScaled finds x / max(max(|x|) over the last axis, c) (milpart.AbsScaled) that only norms
// over the last axis read (a layer_norm's x, an RMS norm found by findRMSNorm), to build them over
// x itself: a norm does not change with the scale of its row, and the division is there to keep
// the Neural Engine's fp16 squares in range, which the HTP's LayerNorm and RmsNorm keep without
// it (TestLayerNormRange: rows to 8500, as Anima's residual stream reaches, at the same error;
// a LayerNorm over (1, 4096, 2048) 5.4 ms with the division, 1.7 without).
func (l *lowerer) findAbsScaled(block *milspec.Block, producer map[string]*milspec.Operation) {
	if !NormUnscaled {
		return
	}
	users := map[string][]*milspec.Operation{}
	for _, op := range block.GetOperations() {
		for _, a := range op.GetInputs() {
			for _, b := range a.GetArguments() {
				if n := b.GetName(); n != "" {
					users[n] = append(users[n], op)
				}
			}
		}
	}
	outputs := map[string]bool{}
	for _, o := range block.GetOutputs() {
		outputs[o] = true
	}
	arg := func(op *milspec.Operation, key string) string {
		a := op.GetInputs()[key]
		if a == nil || len(a.GetArguments()) != 1 {
			return ""
		}
		return a.GetArguments()[0].GetName()
	}
	lastAxis := func(op *milspec.Operation, key string, rank int) bool {
		v := l.ints(op, key, 0)
		return len(v) == 1 && axis(v[0], rank) == uint32(rank-1)
	}
	for _, div := range block.GetOperations() {
		if div.GetType() != "real_div" {
			continue
		}
		name := div.GetOutputs()[0].GetName()
		x, mn := arg(div, "x"), arg(div, "y")
		mx := producer[mn]
		if x == "" || outputs[name] || mx == nil || mx.GetType() != "maximum" || len(users[mn]) != 1 {
			continue
		}
		rn := arg(mx, "x")
		if p := producer[rn]; p == nil || p.GetType() != "reduce_max" {
			rn = arg(mx, "y")
		}
		rm := producer[rn]
		rank := len(shapeOf(div.GetOutputs()[0].GetType()))
		if rm == nil || rm.GetType() != "reduce_max" || len(users[rn]) != 1 || !lastAxis(rm, "axes", rank) {
			continue
		}
		an := arg(rm, "x")
		ab := producer[an]
		if ab == nil || ab.GetType() != "abs" || arg(ab, "x") != x || len(users[an]) != 1 {
			continue
		}
		// every reader a norm over the last axis
		good := len(users[name]) > 0
		for _, u := range users[name] {
			un := u.GetOutputs()[0].GetName()
			switch {
			case u.GetType() == "layer_norm" && arg(u, "x") == name && lastAxis(u, "axes", rank):
			case l.skip[un] && u.GetType() == "mul": // the square of an RMS norm (findRMSNorm)
			case l.rmsOf(un) == name:
			default:
				good = false
			}
		}
		if !good {
			continue
		}
		l.alias[name] = x
		for _, n := range []string{an, rn, mn, name} {
			l.skip[n] = true
		}
		l.p.Ops["norms unscaled"]++
	}
}

// rmsOf is the x of the RMS norm findRMSNorm found as the value name, "" for none.
func (l *lowerer) rmsOf(name string) string {
	if r, ok := l.rms[name]; ok {
		return r.x
	}
	return ""
}

// copyInput is the input t (of the MIL name and shape) multiplied by 1 into a tensor of the
// graph's own (copyInputBytes): over its rows' form when it has one, which the operations in
// the form then read as it is. Over (1, 4096, 2048) as it is, the product took about 9 ms of a
// DiT block (the HTP's elementwise operations over three dimensions; rowsForm).
func (l *lowerer) copyInput(name string, t *qnn.Tensor, shape []int) *qnn.Tensor {
	var f *rowsForm
	if RowsForm && len(shape) == 3 && shape[0] == 1 && shape[1] >= rowsFormRows {
		f = newRowsForm(shape[1], shape[2])
	}
	if f == nil {
		c := l.tmp(name+"__in", shape)
		one := l.tensor(name+"__one", qnn.TensorStatic, ones(len(shape)), f16Bytes(1))
		l.node("ElementWiseMultiply", nil, []*qnn.Tensor{t, one}, c)
		return c
	}
	d := f.dims(shape)
	r := l.tmp(name+"__rows", d)
	l.node("Reshape", nil, []*qnn.Tensor{t}, r)
	c4 := l.tmp(name+"__in", d)
	one := l.tensor(name+"__one", qnn.TensorStatic, ones(4), f16Bytes(1))
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{r, one}, c4)
	c := l.tmp(name+"__in3", shape)
	l.node("Reshape", nil, []*qnn.Tensor{c4}, c)
	l.formed[c] = &value{t: c4, shape: d}
	return c
}

// LinearConv, when true, builds a linear of an fp16 weight over (1, R, K) of many rows as a 1 x 1
// Conv2d over the rows' form (convLinear).
var LinearConv = true

// convLinear builds the linear op (x of the MIL shape (1, R, K), its weight an fp16 constant
// (N, K), its bias optional) as a 1 x 1 Conv2d over (1, a, b, K) and reports whether it did: on
// the HTP 4096 rows from 2048 to 8192 took 16 ms so, 26 as FullyConnected over (R, K) and 39 as
// MatMul (internal/qnn TestLinearForms), and the activations stay in the form the elementwise
// operations around it take (rowsForm).
func (l *lowerer) convLinear(op *milspec.Operation, name string, shape []int, x *value, set func(*qnn.Tensor)) bool {
	if !LinearConv || !RowsForm || len(x.shape) != 3 || x.shape[0] != 1 || x.shape[1] < rowsFormRows {
		return false
	}
	a := op.GetInputs()["weight"].GetArguments()
	if len(a) != 1 || a[0].GetName() == "" {
		return false
	}
	f := newRowsForm(x.shape[1], x.shape[2])
	if f == nil {
		return false
	}
	wname := l.resolve(a[0].GetName())
	var ft *qnn.Tensor
	var n, k int
	if q, ok := l.quant[wname]; ok {
		// int8 with a scale an output channel (the intN formats' scale a row): as the filter's
		// codes with a scale along its last axis
		codes, bits, ws, scales, sshape := l.qparts(q)
		if bits != 8 || len(ws) != 2 || sshape[1] != 1 || ws[1] != x.shape[2] {
			return false
		}
		n, k = ws[0], ws[1]
		data := make([]byte, n*k)
		for o := 0; o < n; o++ {
			for i := 0; i < k; i++ {
				data[i*n+o] = byte(codes[o*k+i])
			}
		}
		t, err := l.g.Tensor(qnn.TensorSpec{Name: fmt.Sprintf("%s__filter%d", name, l.n), Type: qnn.TensorStatic, DataType: qnn.DataTypeSFixed8,
			Dims: dims([]int{1, 1, k, n}), Data: data, Block: &qnn.BlockQuant{Encoding: qnn.EncodingAxis, Bits: 8, Scales: scales, Axis: 3}})
		l.check(err)
		ft = t
		l.p.Ops["weights int8"]++
	} else {
		wc, ok := l.consts[wname]
		if !ok {
			return false
		}
		raw, ws := l.decode(wc)
		if len(ws) != 2 || ws[1] != x.shape[2] {
			return false
		}
		n, k = ws[0], ws[1]
		// (N, K) -> (1, 1, K, N)
		filter := make([]byte, len(raw))
		for o := 0; o < n; o++ {
			for i := 0; i < k; i++ {
				copy(filter[2*(i*n+o):2*(i*n+o)+2], raw[2*(o*k+i):2*(o*k+i)+2])
			}
		}
		ft = l.tensor(fmt.Sprintf("%s__filter%d", name, l.n), qnn.TensorStatic, []int{1, 1, k, n}, filter)
	}
	l.n++
	l.form = f
	xv := l.inForm(x)
	l.form = nil
	in := []*qnn.Tensor{xv.t, ft}
	if l.has(op, "bias") {
		b := l.in(op, "bias")
		if numel(b.shape) != n {
			return false
		}
		bt := b.t
		if len(b.shape) != 1 {
			bt = l.tmp(name+"__bias", []int{n})
			l.node("Reshape", nil, []*qnn.Tensor{b.t}, bt)
		}
		in = append(in, bt)
	}
	st, err := l.g.ParamU32s("stride", name+"__stride", []uint32{1, 1})
	l.check(err)
	pd, err := l.g.ParamU32sShaped("pad_amount", name+"__pad", []uint32{2, 2}, []uint32{0, 0, 0, 0})
	l.check(err)
	d := []int{1, f.a, f.b, n}
	y := l.tmp(name+"__conv", d)
	l.node("Conv2d", []qnn.Param{st, pd}, in, y)
	l.p.Ops["linears as conv"]++
	t := l.out(name, shape)
	l.node("Reshape", nil, []*qnn.Tensor{y}, t)
	set(t)
	l.formed[t] = &value{t: y, shape: d}
	return true
}
