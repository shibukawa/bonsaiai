//go:build arm64 || amd64

// Package qnnlower builds a MIL program made by internal/mlpackage as a QNN graph for the HTP
// (Qualcomm's Hexagon NPU), as internal/ovlower writes one as OpenVINO IR: the architectures of
// internal/llm describe their models once, as MIL, and each MIL operation becomes one or a few
// QNN operations of the qti.aisw package.
//
// The translation is strict: an operation, an input or a setting it does not know stops it with
// an error. Every value is fp16; weights must be fp16 (a quantized form is not lowered yet).
package qnnlower

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/binview"
	"github.com/shibukawa/bonsaiai/internal/milspec"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/qnn"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// Program is a MIL function built in a QNN graph: its inputs and outputs by MIL name.
type Program struct {
	Inputs, Outputs   map[string]*qnn.Tensor
	InShape, OutShape map[string][]int
	// Ops counts the QNN operations added, by type.
	Ops map[string]int
	// Cut is the MIL operation a program cut short (CutOps) ends at, "" for a whole one.
	Cut string
	// ImageRules: some of its operations took an image model's rules (ImageRulesVersion).
	ImageRules bool
}

// copyInputBytes is the size from which an input that an add or a sub reads is first multiplied
// by 1 into a tensor of the graph's own (summedInputs). HNRD 2.41 failed to finalize Anima's DiT
// blocks at 1024 x 1024 with QNN_COMMON_ERROR_MEM_ALLOC whenever the residual stream, an input of
// (1, 4096, 2048), was added to at the end of a block; the first block, whose stream the patch
// embedding makes inside the graph, finalized. A Reshape or a Cast of the input is folded away and
// fails as well; the product by 1 is not, and costs a pass over the input (about 1 ms of a block's
// 530). Inputs smaller than this (a language model's rows) are read as they are.
const copyInputBytes = 4 << 20

// CopyInputs, when true, copies the inputs copyInputBytes names (for checking what it changes).
var CopyInputs = true

// CutOps, when more than 0, lowers only that many of a function's operations (those that make a
// value), the last one's value the program's one output: the time of a program up to an
// operation, where the HTP reports no operation's own (for measuring).
var CutOps int

// Lower adds the MIL function fn to the graph g (not finalized). weights is the MIL weight
// file (weight.bin) that fn's blob values point into. extra names MIL values computed inside
// the function to output as well (under their names), to compare them.
func Lower(g *qnn.Graph, fn *milspec.Function, weights io.ReaderAt, extra ...string) (p *Program, err error) {
	return lower(g, fn, weights, nil, rules{}, extra...)
}

// rules are the lowerings an architecture's programs take besides the others' (rulesOf).
type rules struct {
	rootDivide bool // the norms' guards' divisions by the root twice (RootDivide)
	expFloor   bool // exp(max(x, -64)) (ExpFloor)
	streams    bool // copies of a value times a weight per copy as a broadcast (StreamsBroadcast)
	precise    bool // sigmoids through Tanh, exact GELUs in the tanh form (PreciseActivations)
}

// lower is Lower with the ranges of the linears (RangesFile) and an architecture's rules.
func lower(g *qnn.Graph, fn *milspec.Function, weights io.ReaderAt, ranges map[string]Range, r rules, extra ...string) (p *Program, err error) {
	block := fn.GetBlockSpecializations()[fn.GetOpset()]
	if block == nil {
		return nil, fmt.Errorf("qnnlower: the function has no block for opset %q", fn.GetOpset())
	}
	l := &lowerer{
		g: g, weights: weights, ranges: ranges, rootDivide: r.rootDivide, expFloor: r.expFloor, streams: r.streams, streamCopies: map[string]string{}, precise: r.precise, rootDiv: map[string]bool{}, mlp: map[string]gatedMLP{}, taps: map[string]convTaps{}, made: map[string]*value{},
		vals: map[string]*value{}, consts: map[string]*milspec.Value{}, alias: map[string]string{}, formed: map[*qnn.Tensor]*value{},
		outName: map[string]string{},
		skip:    map[string]bool{}, silu: map[string]string{}, scoreScale: map[string]float32{}, expSigmoid: map[string]expSigmoid{}, rms: map[string]rmsNorm{}, rmsGamma: map[string]rmsGamma{}, rotate: map[string]string{}, quant: map[string]*milspec.Operation{}, qw: map[string]*value{},
		p: &Program{Inputs: map[string]*qnn.Tensor{}, Outputs: map[string]*qnn.Tensor{},
			InShape: map[string][]int{}, OutShape: map[string][]int{}, Ops: map[string]int{}},
	}
	defer func() {
		if r := recover(); r != nil {
			if e, ok := r.(lowerError); ok {
				p, err = nil, e.err
				return
			}
			panic(r)
		}
	}()
	l.lower(fn, block, extra)
	return l.p, nil
}

type value struct {
	t     *qnn.Tensor
	shape []int
	bits  int // a quantized weight's
}

type lowerer struct {
	g       *qnn.Graph
	weights io.ReaderAt
	vals    map[string]*value         // MIL values built so far
	consts  map[string]*milspec.Value // MIL const operations, built when used as a tensor
	alias   map[string]string         // identity outputs: the value they pass on
	outName map[string]string         // MIL values that are the function's outputs: the output's name
	skip    map[string]bool           // operations folded into another (silu)
	// streamCopies are mul outputs that are a value copied along a new axis times a weight per
	// copy (StreamsBroadcast): the copied value, built as a broadcast instead
	streamCopies map[string]string
	silu         map[string]string // real_div outputs that are x / (1 + exp(-x)): their x
	// scoreScale are the matmuls whose scores a constant scales before their softmax: the
	// constant, put on x (findScaledScores)
	scoreScale map[string]float32
	// expSigmoid are the real_div outputs that are c / (1 + exp(z)) or x / (1 + exp(z)) (findSiLU)
	expSigmoid map[string]expSigmoid
	quant      map[string]*milspec.Operation // constexpr_blockwise_shift_scale outputs: weights in int8 or int4
	qw         map[string]*value             // quantized weights built
	ranges     map[string]Range              // the linears' ranges by their weight (RangesFile)
	// rootDivide lowers the norms' guards' divisions by the root twice (RootDivide)
	rootDivide bool
	rootDiv    map[string]bool        // those divisions, by their MIL value
	mlp        map[string]gatedMLP    // w2's outputs of the MLPs built on integers (findGatedMLP)
	taps       map[string]convTaps    // the sums of shifted taps built as one DepthWiseConv2d
	made       map[string]*value      // the function's outputs made so far (CutOps)
	rms        map[string]rmsNorm     // mul outputs that are a * rsqrt(mean(a * a) + eps) over the last axis
	rmsGamma   map[string]rmsGamma    // mul outputs that are an RMS norm times a constant of its last axis
	rotate     map[string]string      // concat outputs that are x's halves turned: their x
	form       *rowsForm              // the operation being built runs over its rows as (1, a, b, C)
	formed     map[*qnn.Tensor]*value // values reshaped for a rowsForm, by their tensor
	p          *Program
	n          int // helper tensors made so far, for unique names

	// expFloor lowers exp(x) as exp(max(x, -64)) (ExpFloor)
	expFloor bool
	// streams builds copies of a value times a weight per copy as a broadcast (StreamsBroadcast)
	streams bool
	// precise lowers sigmoids through Tanh and exact GELUs in the tanh form (PreciseActivations)
	precise bool
}

type lowerError struct{ err error }

func (l *lowerer) fail(format string, args ...any) {
	panic(lowerError{fmt.Errorf("qnnlower: "+format, args...)})
}

func (l *lowerer) check(err error) {
	if err != nil {
		panic(lowerError{fmt.Errorf("qnnlower: %w", err)})
	}
}

func (l *lowerer) lower(fn *milspec.Function, block *milspec.Block, extra []string) {
	producer := map[string]*milspec.Operation{}
	for _, op := range block.GetOperations() {
		for _, o := range op.GetOutputs() {
			producer[o.GetName()] = op
		}
		if op.GetType() == "const" {
			l.consts[op.GetOutputs()[0].GetName()] = op.GetAttributes()["val"]
		}
		if op.GetType() == "identity" {
			if n := op.GetInputs()["x"].GetArguments()[0].GetName(); n != "" {
				l.alias[op.GetOutputs()[0].GetName()] = n
			}
		}
	}
	// An output is the tensor of the operation that computes it, unless that is an input, a
	// constant or another output's: then a copy is made under its name.
	copies := map[string]bool{}
	for _, o := range block.GetOutputs() {
		src := l.resolve(o)
		op := producer[src]
		if op == nil || op.GetType() == "const" || l.outName[src] != "" {
			copies[o] = true
			continue
		}
		l.outName[src] = o
	}
	l.findSiLU(block, producer)
	l.findRMSNorm(block, producer)
	l.findGatedMLP(block, producer)
	l.findConvTaps(block, producer)
	l.findAbsScaled(block, producer)
	l.findHeadRules(block, producer)
	l.findScaledScores(block, producer)
	l.findStreamCopies(block, producer)
	var extras []string
	for _, e := range extra {
		if op := producer[e]; op != nil && op.GetType() != "const" && op.GetType() != "identity" && l.outName[e] == "" && !l.skip[e] {
			l.outName[e] = e
			extras = append(extras, e)
		}
	}
	summed := summedInputs(block)
	for _, in := range fn.GetInputs() {
		tt := in.GetType().GetTensorType()
		if tt == nil || tt.GetDataType() != milspec.DataType_FLOAT16 {
			l.fail("input %s is not an fp16 tensor", in.GetName())
		}
		shape := shapeOf(in.GetType())
		t := l.tensor(in.GetName(), qnn.TensorAppWrite, shape, nil)
		l.p.Inputs[in.GetName()], l.p.InShape[in.GetName()] = t, shape
		if CopyInputs && summed[in.GetName()] && 2*numel(shape) >= copyInputBytes {
			t = l.copyInput(in.GetName(), t, shape)
		}
		l.vals[in.GetName()] = &value{t: t, shape: shape}
	}
	done := 0
	for _, op := range block.GetOperations() {
		l.op(op)
		if CutOps <= 0 || op.GetType() == "const" || op.GetType() == "constexpr_blockwise_shift_scale" {
			continue
		}
		name := op.GetOutputs()[0].GetName()
		v, ok := l.vals[name]
		if !ok {
			continue
		}
		if done++; done < CutOps {
			continue
		}
		// the program up to here, its last value its one output
		t := l.tensor("cut__out", qnn.TensorAppRead, v.shape, nil)
		l.node("Reshape", nil, []*qnn.Tensor{v.t}, t)
		l.p.Outputs, l.p.OutShape = map[string]*qnn.Tensor{"cut__out": t}, map[string][]int{"cut__out": v.shape}
		for o, c := range l.made { // the function's outputs made before the cut, which the graph has
			l.p.Outputs[o], l.p.OutShape[o] = c.t, c.shape
		}
		l.p.Cut = op.GetType() + " " + name
		return
	}
	for _, o := range block.GetOutputs() {
		v := l.value(o)
		if copies[o] {
			t := l.tensor(o, qnn.TensorAppRead, v.shape, nil)
			l.node("Reshape", nil, []*qnn.Tensor{v.t}, t)
			v = &value{t: t, shape: v.shape}
		}
		l.p.Outputs[o], l.p.OutShape[o] = v.t, v.shape
	}
	for _, e := range extras {
		v := l.vals[e]
		l.p.Outputs[e], l.p.OutShape[e] = v.t, v.shape
	}
}

// summedInputs are the names an add or a sub reads directly (copyInputBytes).
func summedInputs(block *milspec.Block) map[string]bool {
	out := map[string]bool{}
	for _, op := range block.GetOperations() {
		if op.GetType() != "add" && op.GetType() != "sub" {
			continue
		}
		for _, key := range []string{"x", "y"} {
			if a := op.GetInputs()[key]; a != nil && len(a.GetArguments()) == 1 {
				out[a.GetArguments()[0].GetName()] = true
			}
		}
	}
	return out
}

func (l *lowerer) resolve(name string) string {
	for {
		a, ok := l.alias[name]
		if !ok {
			return name
		}
		name = a
	}
}

// tensor creates a graph tensor of fp16 values (data for a static one).
func (l *lowerer) tensor(name string, typ uint32, shape []int, data []byte) *qnn.Tensor {
	t, err := l.g.Tensor(qnn.TensorSpec{Name: name, Type: typ, DataType: qnn.DataTypeFloat16, Dims: dims(shape), Data: data})
	l.check(err)
	return t
}

// out creates the tensor for an operation's MIL output: the function's output when it is one.
func (l *lowerer) out(name string, shape []int) *qnn.Tensor {
	if o := l.outName[name]; o != "" {
		t := l.tensor(o, qnn.TensorAppRead, shape, nil)
		l.made[o] = &value{t: t, shape: shape}
		return t
	}
	return l.tensor(name, qnn.TensorNative, shape, nil)
}

// tmp creates a native tensor for a step inside one MIL operation.
func (l *lowerer) tmp(base string, shape []int) *qnn.Tensor {
	l.n++
	return l.tensor(fmt.Sprintf("%s__%d", base, l.n), qnn.TensorNative, shape, nil)
}

func (l *lowerer) node(typ string, params []qnn.Param, in []*qnn.Tensor, out *qnn.Tensor) {
	l.n++
	l.check(l.g.Node(fmt.Sprintf("%s_%d", typ, l.n), typ, params, in, []*qnn.Tensor{out}))
	l.p.Ops[typ]++
}

// value returns the built value of a MIL name, building a constant on first use.
func (l *lowerer) value(name string) *value {
	name = l.resolve(name)
	if v, ok := l.vals[name]; ok {
		return v
	}
	if q, ok := l.quant[name]; ok {
		v := l.dequantized(name, q)
		l.vals[name] = v
		return v
	}
	c, ok := l.consts[name]
	if !ok {
		l.fail("value %s is not defined", name)
	}
	v := l.constant(name, c)
	l.vals[name] = v
	return v
}

func (l *lowerer) binding(b *milspec.Argument_Binding) *value {
	if n := b.GetName(); n != "" {
		return l.value(n)
	}
	l.n++
	return l.constant(fmt.Sprintf("imm__%d", l.n), b.GetValue())
}

func (l *lowerer) in(op *milspec.Operation, key string) *value {
	a := op.GetInputs()[key]
	if a == nil || len(a.GetArguments()) != 1 {
		l.fail("%s %s: input %s missing", op.GetType(), opName(op), key)
	}
	return l.inForm(l.binding(a.GetArguments()[0]))
}

func (l *lowerer) has(op *milspec.Operation, key string) bool {
	a := op.GetInputs()[key]
	return a != nil && len(a.GetArguments()) > 0
}

// constOf returns the input key of op as a constant, or nil when absent.
func (l *lowerer) constOf(op *milspec.Operation, key string) *milspec.Value {
	a := op.GetInputs()[key]
	if a == nil || len(a.GetArguments()) == 0 {
		return nil
	}
	b := a.GetArguments()[0]
	if n := b.GetName(); n != "" {
		c, ok := l.consts[l.resolve(n)]
		if !ok {
			l.fail("%s %s: input %s must be a constant", op.GetType(), opName(op), key)
		}
		return c
	}
	return b.GetValue()
}

// keepBatchedConst leaves a matmul of a constant of more than one batch as one MatMul (a test's
// knob, to see the HTP's own answer).
var keepBatchedConst bool

// replicatePad is MIL's pad of mode replicate: along each axis padded (the amounts are of the
// last axes), its first slice repeated before it and its last after, by StridedSlice, Tile and
// Concat.
func (l *lowerer) replicatePad(op *milspec.Operation, name string, shape []int, emit func(string, []qnn.Param, ...*qnn.Tensor)) {
	x := l.in(op, "x")
	amounts := l.ints(op, "pad")
	rank := len(x.shape)
	if len(amounts)%2 != 0 || len(amounts) > 2*rank {
		l.fail("pad %s: %d amounts for %d axes", name, len(amounts), rank)
	}
	full := make([]int64, 2*rank)
	copy(full[2*rank-len(amounts):], amounts)
	cur, sh := x.t, slices.Clone(x.shape)
	last := -1
	for a := range rank {
		if full[2*a] != 0 || full[2*a+1] != 0 {
			last = a
		}
	}
	if last < 0 {
		emit("Reshape", nil, cur)
		return
	}
	for a := 0; a <= last; a++ {
		before, after := int(full[2*a]), int(full[2*a+1])
		if before == 0 && after == 0 {
			continue
		}
		edge := func(tag string, at, n int) *qnn.Tensor {
			ranges := make([]int32, 0, 3*rank)
			esh := slices.Clone(sh)
			for i := range rank {
				if i == a {
					ranges = append(ranges, int32(at), int32(at+1), 1)
					esh[i] = 1
				} else {
					ranges = append(ranges, 0, int32(sh[i]), 1)
				}
			}
			p, err := l.g.ParamI32s("ranges", fmt.Sprintf("%s__%s%d_ranges", name, tag, a), []uint32{uint32(rank), 3}, ranges)
			l.check(err)
			e := l.tmp(fmt.Sprintf("%s__%s%d", name, tag, a), esh)
			l.node("StridedSlice", []qnn.Param{p}, []*qnn.Tensor{cur}, e)
			if n == 1 {
				return e
			}
			reps := make([]uint32, rank)
			for i := range reps {
				reps[i] = 1
			}
			reps[a] = uint32(n)
			mp, err := l.g.ParamU32s("multiples", fmt.Sprintf("%s__%s%d_reps", name, tag, a), reps)
			l.check(err)
			tsh := slices.Clone(esh)
			tsh[a] = n
			t := l.tmp(fmt.Sprintf("%s__%s%d_tiled", name, tag, a), tsh)
			l.node("Tile", []qnn.Param{mp}, []*qnn.Tensor{e}, t)
			return t
		}
		var parts []*qnn.Tensor
		if before > 0 {
			parts = append(parts, edge("lo", 0, before))
		}
		parts = append(parts, cur)
		if after > 0 {
			parts = append(parts, edge("hi", sh[a]-1, after))
		}
		sh[a] += before + after
		cp := l.g.ParamU32("axis", uint32(a))
		if a == last {
			emit("Concat", []qnn.Param{cp}, parts...)
			return
		}
		c := l.tmp(fmt.Sprintf("%s__cat%d", name, a), slices.Clone(sh))
		l.node("Concat", []qnn.Param{cp}, parts, c)
		cur = c
	}
}

// maybeConst is constOf for a pattern that only looks: nil, not a failure, for an input that is
// not a constant (MOSS's DiT multiplies a slice of its input mod by a layer norm's output, which
// findConvTaps took for a tap's weight).
func (l *lowerer) maybeConst(op *milspec.Operation, key string) *milspec.Value {
	a := op.GetInputs()[key]
	if a == nil || len(a.GetArguments()) == 0 {
		return nil
	}
	if n := a.GetArguments()[0].GetName(); n != "" {
		if _, ok := l.consts[l.resolve(n)]; !ok {
			return nil
		}
	}
	return l.constOf(op, key)
}

func (l *lowerer) ints(op *milspec.Operation, key string, def ...int64) []int64 {
	c := l.constOf(op, key)
	if c == nil {
		if def == nil {
			l.fail("%s %s: input %s missing", op.GetType(), opName(op), key)
		}
		return def
	}
	tv := c.GetImmediateValue().GetTensor()
	if tv == nil || tv.GetInts() == nil {
		l.fail("%s %s: input %s is not an immediate int32 constant", op.GetType(), opName(op), key)
	}
	return binview.Convert[int64](tv.GetInts().GetValues())
}

func (l *lowerer) bools(op *milspec.Operation, key string, n int) []bool {
	c := l.constOf(op, key)
	if c == nil {
		return make([]bool, n)
	}
	v := c.GetImmediateValue().GetTensor().GetBools().GetValues()
	if len(v) != n {
		l.fail("%s %s: %s has %d values for rank %d", op.GetType(), opName(op), key, len(v), n)
	}
	return v
}

func (l *lowerer) boolean(op *milspec.Operation, key string) bool {
	c := l.constOf(op, key)
	if c == nil {
		return false
	}
	v := c.GetImmediateValue().GetTensor().GetBools().GetValues()
	return len(v) == 1 && v[0]
}

func (l *lowerer) float(op *milspec.Operation, key string, def float32) float32 {
	c := l.constOf(op, key)
	if c == nil {
		return def
	}
	raw, shape := l.decode(c)
	if len(raw) != 2 || numel(shape) != 1 {
		l.fail("%s %s: input %s is not a float scalar", op.GetType(), opName(op), key)
	}
	return vecops.F16Value(binary.LittleEndian.Uint16(raw))
}

// decode returns a float constant as fp16 bytes with its shape.
func (l *lowerer) decode(c *milspec.Value) (raw []byte, shape []int) {
	shape = shapeOf(c.GetType())
	if bf := c.GetBlobFileValue(); bf != nil {
		bt, data, err := mlpackage.ReadBlob(l.weights, bf.GetOffset())
		l.check(err)
		switch bt {
		case mlpackage.BlobFloat16:
			return data, shape
		case mlpackage.BlobFloat32:
			return f32ToF16(data), shape
		}
		l.fail("weight blobs of type %d are not lowered (fp16 only)", bt)
	}
	tv := c.GetImmediateValue().GetTensor()
	if tv == nil {
		l.fail("unsupported constant %v", c)
	}
	switch c.GetType().GetTensorType().GetDataType() {
	case milspec.DataType_FLOAT16:
		return tv.GetBytes().GetValues(), shape
	case milspec.DataType_FLOAT32:
		return f32ToF16(binview.EncodeLE(tv.GetFloats().GetValues())), shape
	}
	l.fail("constants of type %v are not lowered as tensors", c.GetType().GetTensorType().GetDataType())
	return nil, nil
}

func (l *lowerer) constant(name string, c *milspec.Value) *value {
	raw, shape := l.decode(c)
	if len(shape) == 0 {
		shape = []int{1}
	}
	return &value{t: l.tensor(name, qnn.TensorStatic, shape, raw), shape: shape}
}

// ranked returns v with leading 1s up to rank n, as numpy broadcasting sees it.
func (l *lowerer) ranked(v *value, n int) *value {
	if len(v.shape) >= n {
		return v
	}
	shape := append(make([]int, n-len(v.shape)), v.shape...)
	for i := 0; i < n-len(v.shape); i++ {
		shape[i] = 1
	}
	t := l.tmp("rank", shape)
	l.node("Reshape", nil, []*qnn.Tensor{v.t}, t)
	return &value{t: t, shape: shape}
}

var binaryOps = map[string]string{"add": "ElementWiseAdd", "sub": "ElementWiseSubtract", "mul": "ElementWiseMultiply",
	"real_div": "ElementWiseDivide", "maximum": "ElementWiseMaximum", "minimum": "ElementWiseMinimum"}

var unaryOps = map[string]string{"exp": "ElementWiseExp", "sigmoid": "Sigmoid", "sin": "ElementWiseSin", "cos": "ElementWiseCos",
	"tanh": "Tanh", "relu": "Relu", "sqrt": "ElementWiseSquareRoot", "abs": "ElementWiseAbs"}

var reduceOps = map[string]string{"reduce_mean": "ReduceMean", "reduce_max": "ReduceMax", "reduce_sum": "ReduceSum"}

func (l *lowerer) op(op *milspec.Operation) {
	typ := op.GetType()
	if len(op.GetOutputs()) != 1 {
		l.fail("%s: %d outputs", typ, len(op.GetOutputs()))
	}
	name := op.GetOutputs()[0].GetName()
	if typ == "const" {
		l.consts[name] = op.GetAttributes()["val"]
		return
	}
	if typ == "constexpr_blockwise_shift_scale" {
		l.quant[name] = op // built where it is read: quantized for a linear, else in fp16
		return
	}
	if l.skip[name] {
		return
	}
	if dt := op.GetOutputs()[0].GetType().GetTensorType().GetDataType(); dt != milspec.DataType_FLOAT16 {
		l.fail("%s %s: output of type %v (fp16 only)", typ, name, dt)
	}
	shape := shapeOf(op.GetOutputs()[0].GetType())
	if len(shape) == 0 {
		shape = []int{1}
	}
	// an elementwise operation over many rows runs over them as (1, a, b, C) (rowsForm)
	mshape := shape
	if imageOps[typ] {
		l.p.ImageRules = true
	}
	if f := l.rowsForm(op, typ, name, shape); f != nil {
		l.p.ImageRules = true
		l.form, shape = f, f.dims(shape)
		defer func() { l.form = nil }()
	}
	set := func(t *qnn.Tensor) { l.vals[name] = &value{t: t, shape: mshape} }
	emit := func(qtyp string, params []qnn.Param, in ...*qnn.Tensor) {
		if l.form != nil {
			t4 := l.tmp(name+"__rows", shape)
			l.node(qtyp, params, in, t4)
			t := l.out(name, mshape)
			l.node("Reshape", nil, []*qnn.Tensor{t4}, t)
			set(t)
			// the next operation in the same form reads t4 itself, not t reshaped back (rowsForm)
			l.formed[t] = &value{t: t4, shape: shape}
			return
		}
		t := l.out(name, shape)
		l.node(qtyp, params, in, t)
		set(t)
	}
	r, isRMS := l.rms[name]
	var weighted []byte // an RMS norm's weight built into its gamma (findHeadRules)
	if g, ok := l.rmsGamma[name]; ok {
		r, isRMS, weighted = l.rms[g.rms], true, g.gamma
	}
	if isRMS {
		// RmsNorm: the HTP's fp16 mean of squares and rsqrt lose about 1% when the mean is under
		// fp16's normal range (a head norm's 6e-6)
		x := l.inForm(l.value(r.x))
		n := x.shape[len(x.shape)-1]
		gamma := weighted
		if gamma == nil {
			gamma = make([]byte, 2*n)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint16(gamma[2*i:], vecops.F16Bits(1))
			}
		}
		g := l.tensor(name+"__gamma", qnn.TensorStatic, []int{n}, gamma)
		beta := l.tensor(name+"__beta", qnn.TensorStatic, []int{n}, make([]byte, 2*n)) // the HTP's fp16 RmsNorm takes it
		p, err := l.g.ParamU32s("axes", name+"__axes", []uint32{uint32(len(x.shape) - 1)})
		l.check(err)
		emit("RmsNorm", []qnn.Param{l.g.ParamF32("epsilon", r.eps), p}, x.t, g, beta)
		return
	}
	if c, ok := l.taps[name]; ok {
		l.convTaps(name, shape, c, set)
		return
	}
	if x, ok := l.rotate[name]; ok {
		l.rotateHalf(name, shape, x, set)
		return
	}
	if e, ok := l.expSigmoid[name]; ok {
		// c / (1 + exp(z)) as c sigmoid(-z), x / (1 + exp(z)) as x sigmoid(-z)
		z := l.inForm(l.value(e.z))
		n := l.tmp(name+"__neg", z.shape)
		l.node("ElementWiseMultiply", nil, []*qnn.Tensor{z.t, l.tensor(name+"__m1", qnn.TensorStatic, ones(len(z.shape)), f16Bytes(-1))}, n)
		precise := l.precise
		l.precise = precise || e.precise
		s := l.sigmoid(name, &value{t: n, shape: z.shape})
		l.precise = precise
		switch {
		case e.x != "":
			emit("ElementWiseMultiply", nil, l.inForm(l.value(e.x)).t, s)
		case e.c == 1:
			emit("Reshape", nil, s)
		default:
			emit("ElementWiseMultiply", nil, s, l.tensor(name+"__c", qnn.TensorStatic, ones(len(z.shape)), f16Bytes(e.c)))
		}
		return
	}
	if a, ok := l.silu[name]; ok {
		// x / (1 + exp(-x)) as x times sigmoid(x): the HTP's exp is about 5% off past e^7
		l.siluOf(name, l.inForm(l.value(a)), emit)
		return
	}
	switch typ {
	case "identity":
		if _, ok := l.alias[name]; !ok {
			emit("Reshape", nil, l.in(op, "x").t)
		}
	case "add", "sub", "mul", "real_div", "maximum", "minimum":
		if v, ok := l.streamCopies[name]; ok {
			// (1, s, n, d) copies of v (1, s, d) times w (1, s, n, 1) as v (1, s, 1, d) times w,
			// broadcast (StreamsBroadcast)
			src := l.value(v)
			o := l.tmp(name+"__v", []int{shape[0], shape[1], 1, shape[3]})
			l.node("Reshape", nil, []*qnn.Tensor{src.t}, o)
			emit("ElementWiseMultiply", nil, o, l.ranked(l.in(op, "y"), len(shape)).t)
			return
		}
		x, y := l.ranked(l.in(op, "x"), len(shape)), l.ranked(l.in(op, "y"), len(shape))
		if l.rootDiv[name] {
			// x / y as x · rsqrt(y) · rsqrt(y): the HTP divides 128 rows by a reciprocal, which
			// for y of 41536 (gpt-oss's residual, RootDivide) is below fp16's normal range, and
			// the row became NaN; rsqrt(41536) is 0.0049
			r := l.tmp(name+"__rsqrt", y.shape)
			l.node("ElementWiseRsqrt", nil, []*qnn.Tensor{y.t}, r)
			h := l.tmp(name+"__half", shape)
			l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x.t, r}, h)
			emit("ElementWiseMultiply", nil, h, r)
			return
		}
		emit(binaryOps[typ], nil, x.t, y.t)
	case "exp", "sigmoid", "sin", "cos", "tanh", "relu", "sqrt", "abs":
		x := l.in(op, "x")
		if typ == "exp" && l.expFloor {
			// exp(max(x, -64)), the same in fp16 (e^-17 is under its smallest value): the HTP's
			// exp gives NaN or Inf for x of about -1e4 and below, scores masked by -1e4 less
			// their row's largest (ExpFloor)
			c := l.tmp(name+"__floor", x.shape)
			l.node("ElementWiseMaximum", nil, []*qnn.Tensor{x.t, l.tensor(name+"__min", qnn.TensorStatic, []int{1}, f16Bytes(-64))}, c)
			emit(unaryOps[typ], nil, c)
			return
		}
		emit(unaryOps[typ], nil, x.t)
	case "log":
		// log(x + epsilon) (Qwen4's softplus, written out by its builder)
		x := l.in(op, "x")
		if eps := l.float(op, "epsilon", 0); eps != 0 {
			e := l.tensor(name+"__eps", qnn.TensorStatic, ones(len(shape)), f16Bytes(eps))
			s := l.tmp(name+"__x", shape)
			l.node("ElementWiseAdd", nil, []*qnn.Tensor{x.t, e}, s)
			emit("ElementWiseLog", nil, s)
			return
		}
		emit("ElementWiseLog", nil, x.t)
	case "rsqrt":
		// 1 / sqrt(x + epsilon)
		x := l.in(op, "x")
		eps := l.float(op, "epsilon", 1e-12)
		e := l.tensor(fmt.Sprintf("%s__eps", name), qnn.TensorStatic, ones(len(shape)), f16Bytes(eps))
		s := l.tmp(name, shape)
		l.node("ElementWiseAdd", nil, []*qnn.Tensor{x.t, e}, s)
		emit("ElementWiseRsqrt", nil, s)
	case "softmax":
		ax := axis(l.ints(op, "axis", -1)[0], len(mshape))
		if l.form != nil {
			ax = uint32(len(shape) - 1) // rowsForm took the last alone
		}
		emit("Softmax", []qnn.Param{l.g.ParamU32("axis", ax), l.g.ParamF32("beta", 1)}, l.in(op, "x").t)
	case "reduce_mean", "reduce_max", "reduce_sum":
		x := l.in(op, "x")
		var axes []uint32
		for _, a := range l.ints(op, "axes") {
			axes = append(axes, axis(a, len(x.shape)))
		}
		if l.form != nil {
			axes = []uint32{uint32(len(x.shape) - 1)} // rowsForm took the last alone
		}
		if n := reduced(x.shape, axes); typ == "reduce_mean" && len(axes) > 1 && n > 4096 {
			// a mean over many values an axis at a time: the HTP's ReduceMean over the 240 × 240
			// pixels of PP-OCR's detector (a squeeze-and-excitation's) gave Inf where the mean
			// was 4 (its sum past fp16's 65504)
			h := x.t
			sh := slices.Clone(x.shape)
			for i, a := range slices.Backward(slices.Sorted(slices.Values(axes))) {
				sh[a] = 1
				o := l.tmp(fmt.Sprintf("%s__mean%d", name, i), slices.Clone(sh))
				p, err := l.g.ParamU32s("axes", fmt.Sprintf("%s__axes%d", name, i), []uint32{a})
				l.check(err)
				l.node("ReduceMean", []qnn.Param{p, l.g.ParamBool("keep_dims", true)}, []*qnn.Tensor{h}, o)
				h = o
			}
			emit("Reshape", nil, h)
			return
		}
		p, err := l.g.ParamU32s("axes", name+"__axes", axes)
		l.check(err)
		emit(reduceOps[typ], []qnn.Param{p, l.g.ParamBool("keep_dims", l.boolean(op, "keep_dims"))}, x.t)
	case "matmul":
		if c, ok := l.scoreScale[name]; ok {
			// softmax(x yᵀ c) as softmax((x c) yᵀ)
			x := l.in(op, "x")
			xs := l.tmp(name+"__xscaled", x.shape)
			l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x.t, l.tensor(name+"__scale", qnn.TensorStatic, ones(len(x.shape)), f16Bytes(c))}, xs)
			params := []qnn.Param{l.g.ParamBool("transpose_in0", l.boolean(op, "transpose_x")), l.g.ParamBool("transpose_in1", l.boolean(op, "transpose_y"))}
			emit("MatMul", params, xs, l.in(op, "y").t)
			return
		}
		params := []qnn.Param{l.g.ParamBool("transpose_in0", l.boolean(op, "transpose_x")), l.g.ParamBool("transpose_in1", l.boolean(op, "transpose_y"))}
		if yc := l.maybeConst(op, "y"); yc != nil && l.form == nil && !keepBatchedConst {
			if raw, ys := l.decode(yc); len(ys) == 4 && ys[0] > 1 && ys[1] > 1 && len(shape) == 4 {
				// a constant y of more than one batch and more than one head (Supertonic's style
				// keys (2, 2, 128, 50), a set for the guided and one for the unguided half) gave
				// the HTP's MatMul wrong values (TestBatchedConstMatMul: relative error 1; (2, 1,
				// 128, 50), (1, 2, 128, 50) and the TTS depthformer's (12, 1024, 2017) are right):
				// a MatMul a batch, each with its own constant, joined
				x := l.in(op, "x")
				per := len(raw) / ys[0]
				var outs []*qnn.Tensor
				for bi := range ys[0] {
					xb := x.t
					if x.shape[0] > 1 {
						ranges := make([]int32, 0, 3*len(x.shape))
						xsh := slices.Clone(x.shape)
						for i, d := range x.shape {
							if i == 0 {
								ranges = append(ranges, int32(bi), int32(bi+1), 1)
								xsh[0] = 1
							} else {
								ranges = append(ranges, 0, int32(d), 1)
							}
						}
						rp, err := l.g.ParamI32s("ranges", fmt.Sprintf("%s__x%d_ranges", name, bi), []uint32{uint32(len(x.shape)), 3}, ranges)
						l.check(err)
						xb = l.tmp(fmt.Sprintf("%s__x%d", name, bi), xsh)
						l.node("StridedSlice", []qnn.Param{rp}, []*qnn.Tensor{x.t}, xb)
					}
					ysh := append([]int{1}, ys[1:]...)
					l.n++
					yb := l.tensor(fmt.Sprintf("%s__y%d", name, bi), qnn.TensorStatic, ysh, raw[bi*per:(bi+1)*per])
					osh := append([]int{1}, shape[1:]...)
					o := l.tmp(fmt.Sprintf("%s__o%d", name, bi), osh)
					bp := []qnn.Param{l.g.ParamBool("transpose_in0", l.boolean(op, "transpose_x")), l.g.ParamBool("transpose_in1", l.boolean(op, "transpose_y"))}
					l.node("MatMul", bp, []*qnn.Tensor{xb, yb}, o)
					outs = append(outs, o)
				}
				emit("Concat", []qnn.Param{l.g.ParamU32("axis", 0)}, outs...)
				return
			}
		}
		emit("MatMul", params, l.in(op, "x").t, l.in(op, "y").t)
	case "linear":
		l.linear(op, name, shape, set)
	case "reshape":
		emit("Reshape", nil, l.in(op, "x").t)
	case "transpose":
		var perm []uint32
		for _, a := range l.ints(op, "perm") {
			perm = append(perm, axis(a, len(shape)))
		}
		p, err := l.g.ParamU32s("perm", name+"__perm", perm)
		l.check(err)
		emit("Transpose", []qnn.Param{p}, l.in(op, "x").t)
	case "slice_by_index":
		l.slice(op, name, shape, set)
	case "silu":
		// x times sigmoid(x), as blocks.SiLU's exp form is built (the HTP's exp is off past e^7)
		l.siluOf(name, l.in(op, "x"), emit)
	case "elu":
		// max(x, 0) + alpha (exp(min(x, 0)) - 1), the exp's input floored at -30 (e^-30 is under
		// fp16's smallest value, and the HTP's exp gives NaN or Inf for x of about -1e4 and below:
		// ExpFloor): Magenta's SpectroStream decoder and encoder
		x := l.in(op, "x")
		alpha := l.float(op, "alpha", 1)
		scalar := func(n string, v float32) *qnn.Tensor {
			return l.tensor(name+"__"+n, qnn.TensorStatic, []int{1}, f16Bytes(v))
		}
		zero := scalar("zero", 0)
		neg := l.tmp(name+"__neg", x.shape)
		l.node("ElementWiseMinimum", nil, []*qnn.Tensor{x.t, zero}, neg)
		floor := l.tmp(name+"__floor", x.shape)
		l.node("ElementWiseMaximum", nil, []*qnn.Tensor{neg, scalar("min", -30)}, floor)
		e := l.tmp(name+"__exp", x.shape)
		l.node("ElementWiseExp", nil, []*qnn.Tensor{floor}, e)
		em1 := l.tmp(name+"__em1", x.shape)
		l.node("ElementWiseSubtract", nil, []*qnn.Tensor{e, scalar("one", 1)}, em1)
		if alpha != 1 {
			s := l.tmp(name+"__scaled", x.shape)
			l.node("ElementWiseMultiply", nil, []*qnn.Tensor{em1, scalar("alpha", alpha)}, s)
			em1 = s
		}
		pos := l.tmp(name+"__pos", x.shape)
		l.node("ElementWiseMaximum", nil, []*qnn.Tensor{x.t, zero}, pos)
		emit("ElementWiseAdd", nil, pos, em1)
	case "erf":
		// tanh((2 / sqrt(pi)) (x + 0.0894 x^3)): the tanh form of the exact GELU, 0.5 x (1 +
		// erf(x / sqrt(2))), as erf (QNN has no erf; Supertonic's GELUs are written with it)
		x := l.in(op, "x")
		scalar := func(n string, v float32) *qnn.Tensor {
			return l.tensor(name+"__"+n, qnn.TensorStatic, []int{1}, f16Bytes(v))
		}
		x2 := l.tmp(name+"__x2", x.shape)
		l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x.t, x.t}, x2)
		c := l.tmp(name+"__c", x.shape)
		l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x2, scalar("b", 0.044715*2)}, c)
		c1 := l.tmp(name+"__c1", x.shape)
		l.node("ElementWiseAdd", nil, []*qnn.Tensor{c, scalar("one", 1)}, c1)
		u := l.tmp(name+"__u", x.shape)
		l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x.t, c1}, u)
		v := l.tmp(name+"__v", x.shape)
		l.node("ElementWiseMultiply", nil, []*qnn.Tensor{u, scalar("a", float32(2/math.Sqrt(math.Pi)))}, v)
		emit("Tanh", nil, v)
	case "softplus":
		// log(1 + exp(x)) as max(x, 0) + log(1 + exp(-|x|)), which overflows nowhere
		x := l.in(op, "x")
		scalar := func(n string, v float32) *qnn.Tensor {
			return l.tensor(name+"__"+n, qnn.TensorStatic, []int{1}, f16Bytes(v))
		}
		a := l.tmp(name+"__abs", x.shape)
		l.node("ElementWiseAbs", nil, []*qnn.Tensor{x.t}, a)
		na := l.tmp(name+"__nabs", x.shape)
		l.node("ElementWiseMultiply", nil, []*qnn.Tensor{a, scalar("neg", -1)}, na)
		e := l.tmp(name+"__exp", x.shape)
		l.node("ElementWiseExp", nil, []*qnn.Tensor{na}, e)
		e1 := l.tmp(name+"__e1", x.shape)
		l.node("ElementWiseAdd", nil, []*qnn.Tensor{e, scalar("one", 1)}, e1)
		lg := l.tmp(name+"__log", x.shape)
		l.node("ElementWiseLog", nil, []*qnn.Tensor{e1}, lg)
		r := l.tmp(name+"__relu", x.shape)
		l.node("Relu", nil, []*qnn.Tensor{x.t}, r)
		emit("ElementWiseAdd", nil, r, lg)
	case "pad":
		// constant padding (LFM3's short convolutions in a whole program: d1's): QNN's Pad, the
		// amounts (before, after) an axis
		mode := l.str(op, "mode", "constant")
		if mode == "replicate" {
			// the edge frames repeated (Supertonic's convolutions pad their sequence with its
			// first and last frames): QNN's edge scheme gave NaN on the HTP (TestSpeechOps)
			l.replicatePad(op, name, shape, emit)
			return
		}
		if mode != "constant" {
			l.fail("pad %s: mode %s is not supported", name, mode)
		}
		x := l.in(op, "x")
		amounts := l.ints(op, "pad")
		if len(amounts)%2 != 0 || len(amounts) > 2*len(x.shape) {
			l.fail("pad %s: %d amounts for %d axes", name, len(amounts), len(x.shape))
		}
		// the amounts are of the last axes (LFM3's: the sequence and the width of (1, s, d))
		u := make([]uint32, 2*len(x.shape))
		for i, a := range amounts {
			if a < 0 {
				l.fail("pad %s: amount %d", name, a)
			}
			u[len(u)-len(amounts)+i] = uint32(a)
		}
		p, err := l.g.ParamU32sShaped("pad_amount", name+"__pad", []uint32{uint32(len(x.shape)), 2}, u)
		l.check(err)
		emit("Pad", []qnn.Param{l.g.ParamU32("scheme", 0), p, l.g.ParamF32("pad_constant_value", l.float(op, "constant_val", 0))}, x.t)
	case "gelu":
		l.gelu(op, name, shape, emit)
	case "layer_norm":
		l.layerNorm(op, name, shape, emit)
	case "tile":
		var reps []uint32
		for _, r := range l.ints(op, "reps") {
			reps = append(reps, uint32(r))
		}
		x := l.in(op, "x")
		if len(x.shape) == 5 && x.shape[0] == 1 && reps[0] == 1 {
			// a Tile of five axes after a linear crashed the HTP at run time (QnnGraph_execute
			// 1003, then 1007 for every call: PlamoBiModel's values repeated for its query heads,
			// (1, 1, 1, s, d) to (1, 1, 16, s, d)); the same on four axes, the leading 1 dropped,
			// runs (tile4)
			x4 := l.tmp(name+"__x4", x.shape[1:])
			l.node("Reshape", nil, []*qnn.Tensor{x.t}, x4)
			p, err := l.g.ParamU32s("multiples", name+"__multiples", reps[1:])
			l.check(err)
			t4 := l.tmp(name+"__t4", shape[1:])
			l.node("Tile", []qnn.Param{p}, []*qnn.Tensor{x4}, t4)
			emit("Reshape", nil, t4)
			return
		}
		p, err := l.g.ParamU32s("multiples", name+"__multiples", reps)
		l.check(err)
		emit("Tile", []qnn.Param{p}, x.t)
	case "conv":
		l.conv(op, name, shape, set)
	case "conv_transpose":
		l.convTranspose(op, name, shape, set)
	case "clip":
		// min(max(x, alpha), beta)
		x := l.in(op, "x")
		lo := l.tensor(name+"__alpha", qnn.TensorStatic, []int{1}, f16Bytes(l.float(op, "alpha", 0)))
		hi := l.tensor(name+"__beta", qnn.TensorStatic, []int{1}, f16Bytes(l.float(op, "beta", 0)))
		m := l.tmp(name+"__max", x.shape)
		l.node("ElementWiseMaximum", nil, []*qnn.Tensor{x.t, lo}, m)
		emit("ElementWiseMinimum", nil, m, hi)
	case "upsample_nearest_neighbor":
		l.upsample(op, name, shape, set)
	case "max_pool":
		l.maxPool(op, name, shape, set)
	case "pixel_shuffle":
		l.pixelShuffle(op, name, shape, set)
	case "concat":
		if l.boolean(op, "interleave") {
			l.fail("concat %s: interleave is not supported", name)
		}
		var xs []*qnn.Tensor
		for _, a := range op.GetInputs()["values"].GetArguments() {
			xs = append(xs, l.binding(a).t)
		}
		emit("Concat", []qnn.Param{l.g.ParamU32("axis", axis(l.ints(op, "axis")[0], len(shape)))}, xs...)
	default:
		l.fail("operation %s (%s) is not supported", typ, name)
	}
}

// siluOf is x sigmoid(x) for an operation name; under PreciseActivations h + h tanh(h) of h = x / 2,
// the same as x (0.5 + 0.5 tanh(x / 2)) in four operations, not five (RTMDet-m's 112 SiLUs: a
// call 60 → 54 ms; h + h tanh(h) gave rtmdet-m 50 % off on the HTP, h (1 + tanh(h)) is right).
func (l *lowerer) siluOf(name string, x *value, emit func(string, []qnn.Param, ...*qnn.Tensor)) {
	if !l.precise {
		emit("ElementWiseMultiply", nil, x.t, l.sigmoid(name, x))
		return
	}
	half := l.tensor(name+"__half", qnn.TensorStatic, ones(len(x.shape)), f16Bytes(0.5))
	h := l.tmp(name+"__h", x.shape)
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x.t, half}, h)
	th := l.tmp(name+"__tanh", x.shape)
	l.node("Tanh", nil, []*qnn.Tensor{h}, th)
	one := l.tensor(name+"__one", qnn.TensorStatic, ones(len(x.shape)), f16Bytes(1))
	th1 := l.tmp(name+"__tanh1", x.shape)
	l.node("ElementWiseAdd", nil, []*qnn.Tensor{th, one}, th1)
	emit("ElementWiseMultiply", nil, h, th1)
}

// sigmoid is sigmoid(x) for an operation name: the HTP's Sigmoid, else, under PreciseActivations,
// 0.5 + 0.5 tanh(x / 2), whose fp16 is as close as the CPU's (the HTP's Sigmoid, which its driver
// says it has no high precision form of, took LFM3-Audio's encoder's SiLU 0.56 % off where fp16
// is 0.06 %).
func (l *lowerer) sigmoid(name string, x *value) *qnn.Tensor {
	s := l.tmp(name+"__sigmoid", x.shape)
	if !l.precise {
		l.node("Sigmoid", nil, []*qnn.Tensor{x.t}, s)
		return s
	}
	half := l.tensor(name+"__half", qnn.TensorStatic, ones(len(x.shape)), f16Bytes(0.5))
	h := l.tmp(name+"__h", x.shape)
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{x.t, half}, h)
	th := l.tmp(name+"__tanh", x.shape)
	l.node("Tanh", nil, []*qnn.Tensor{h}, th)
	th2 := l.tmp(name+"__tanh2", x.shape)
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{th, half}, th2)
	l.node("ElementWiseAdd", nil, []*qnn.Tensor{th2, half}, s)
	return s
}

// linear is x · weightᵀ (+ bias) with x of any rank: FullyConnected over the rows of x seen as
// a matrix, then the MIL shape again.
func (l *lowerer) linear(op *milspec.Operation, name string, shape []int, set func(*qnn.Tensor)) {
	if m, ok := l.mlp[name]; ok {
		l.gatedMLP(name, shape, m, set)
		return
	}
	x := l.in(op, "x")
	var w *value
	var wname string
	if a := op.GetInputs()["weight"].GetArguments(); len(a) == 1 && a[0].GetName() != "" {
		wname = l.resolve(a[0].GetName())
		if _, ranged := l.ranges[wname]; !ranged && l.convLinear(op, name, shape, x, set) {
			return
		}
		if q, ok := l.quant[wname]; ok {
			w = l.quantizedWeight(wname, q)
		}
	}
	if w != nil && (w.bits == 8 || w.bits == 4) && !l.has(op, "bias") {
		if r, ok := l.ranges[wname]; ok && r.In > 0 && r.Out > 0 {
			l.a16Linear(name, shape, x, w, r, set)
			return
		}
	}
	if w == nil {
		w = l.in(op, "weight")
	}
	if len(w.shape) != 2 {
		l.fail("linear %s: weight of rank %d", name, len(w.shape))
	}
	k, n := w.shape[1], w.shape[0]
	rows := numel(x.shape) / k
	in := []*qnn.Tensor{x.t, w.t}
	x2 := x.t
	if len(x.shape) != 2 {
		x2 = l.tmp(name+"__x", []int{rows, k})
		l.node("Reshape", nil, []*qnn.Tensor{x.t}, x2)
		in[0] = x2
	}
	if l.has(op, "bias") {
		in = append(in, l.in(op, "bias").t)
	}
	if len(shape) == 2 {
		t := l.out(name, shape)
		l.node("FullyConnected", nil, in, t)
		set(t)
		return
	}
	y := l.tmp(name+"__y", []int{rows, n})
	l.node("FullyConnected", nil, in, y)
	t := l.out(name, shape)
	l.node("Reshape", nil, []*qnn.Tensor{y}, t)
	set(t)
}

// RangesFile is the name of the ranges of a program's linears inside it (.mlpackage), written
// by internal/llm/calib when the program is converted: a linear of an int8 weight it has is
// built on the HTP's integer path, its activations 16 bit integers in ±those (Quantize,
// FullyConnected, Dequantize). On a Snapdragon X2 Plus 8 layers of 2048 × 7680 int8 weights
// read at 95 GB/s that way, 1.32 ms against fp16 activations' 2.13 and fp16 weights' 2.62
// (internal/qnn TestA16Weights, TestQuantVariants).
const RangesFile = "qnn-ranges.json"

// Range is a linear's largest input and output magnitudes (calib.Linear).
type Range struct {
	In    float32 `json:"in"`
	Out   float32 `json:"out"`
	InRMS float32 `json:"in_rms"`
}

// readRanges reads the ranges inside the program at path, by the MIL name of each linear's
// weight; nil when it has none.
func readRanges(path string) (map[string]Range, error) {
	b, err := os.ReadFile(filepath.Join(path, RangesFile))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var r struct {
		Linears map[string]Range `json:"linears"`
	}
	if err := json.Unmarshal(b, &r); err != nil {
		return nil, fmt.Errorf("qnnlower: %s: %w", RangesFile, err)
	}
	return r.Linears, nil
}

// u16 is a 16 bit activation tensor over ±r.
func (l *lowerer) u16(name string, shape []int, r float32) *qnn.Tensor {
	t, err := l.g.Tensor(qnn.TensorSpec{Name: name, Type: qnn.TensorNative, DataType: qnn.DataTypeUFix16, Dims: dims(shape),
		Block: &qnn.BlockQuant{Encoding: qnn.EncodingScaleOffset, Scales: []float32{2 * r / 65536}, Offset: -32768}})
	l.check(err)
	return t
}

// a16Linear is x · wᵀ with w int8 a scale a row, x and the result 16 bit integers over the
// ranges r (Ranges): Quantize, FullyConnected, Dequantize.
func (l *lowerer) a16Linear(name string, shape []int, x, w *value, r Range, set func(*qnn.Tensor)) {
	k, n := w.shape[1], w.shape[0]
	rows := numel(x.shape) / k
	x2 := x.t
	if len(x.shape) != 2 {
		x2 = l.tmp(name+"__x", []int{rows, k})
		l.node("Reshape", nil, []*qnn.Tensor{x.t}, x2)
	}
	xq := l.u16(name+"__xq", []int{rows, k}, r.In)
	l.node("Quantize", nil, []*qnn.Tensor{x2}, xq)
	yq := l.u16(name+"__yq", []int{rows, n}, r.Out)
	l.node("FullyConnected", nil, []*qnn.Tensor{xq, w.t}, yq)
	var y *qnn.Tensor
	if len(shape) == 2 {
		y = l.out(name, shape)
	} else {
		y = l.tmp(name+"__y", []int{rows, n})
	}
	l.node("Dequantize", nil, []*qnn.Tensor{yq}, y)
	l.p.Ops["linears a16w8"]++
	if len(shape) != 2 {
		t := l.out(name, shape)
		l.node("Reshape", nil, []*qnn.Tensor{y}, t)
		y = t
	}
	set(y)
}

// slice is MIL's slice_by_index with the masks resolved against the input's shape into
// StridedSlice's ranges; a squeezed axis is reshaped away after.
func (l *lowerer) slice(op *milspec.Operation, name string, shape []int, set func(*qnn.Tensor)) {
	x := l.in(op, "x")
	n := len(x.shape)
	one := make([]int64, n)
	for i := range one {
		one[i] = 1
	}
	begin, end, stride := l.ints(op, "begin"), l.ints(op, "end"), l.ints(op, "stride", one...)
	bm, em, sq := l.bools(op, "begin_mask", n), l.bools(op, "end_mask", n), l.bools(op, "squeeze_mask", n)
	ranges := make([]int32, 0, 3*n)
	sliced := make([]int, n)
	squeeze := false
	for i := 0; i < n; i++ {
		d := int64(x.shape[i])
		b, e, s := begin[i], end[i], stride[i]
		if s <= 0 {
			l.fail("slice_by_index %s: stride %d", name, s)
		}
		if bm[i] {
			b = 0
		}
		if em[i] {
			e = d
		}
		if b < 0 {
			b += d
		}
		if e < 0 {
			e += d
		}
		b, e = min(max(b, 0), d), min(max(e, 0), d)
		if sq[i] {
			e, squeeze = b+1, true
		}
		ranges = append(ranges, int32(b), int32(e), int32(s))
		sliced[i] = int((e - b + s - 1) / s)
	}
	p, err := l.g.ParamI32s("ranges", name+"__ranges", []uint32{uint32(n), 3}, ranges)
	l.check(err)
	if !squeeze && equal(sliced, shape) {
		t := l.out(name, shape)
		l.node("StridedSlice", []qnn.Param{p}, []*qnn.Tensor{x.t}, t)
		set(t)
		return
	}
	s := l.tmp(name+"__s", sliced)
	l.node("StridedSlice", []qnn.Param{p}, []*qnn.Tensor{x.t}, s)
	t := l.out(name, shape)
	l.node("Reshape", nil, []*qnn.Tensor{s}, t)
	set(t)
}

func axis(a int64, rank int) uint32 {
	if a < 0 {
		a += int64(rank)
	}
	return uint32(a)
}

func shapeOf(t *milspec.ValueType) []int {
	tt := t.GetTensorType()
	shape := make([]int, len(tt.GetDimensions()))
	for i, d := range tt.GetDimensions() {
		shape[i] = int(d.GetConstant().GetSize())
	}
	return shape
}

func dims(shape []int) []uint32 {
	d := make([]uint32, len(shape))
	for i, x := range shape {
		d[i] = uint32(x)
	}
	return d
}

func ones(n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = 1
	}
	return s
}

func numel(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

func equal(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func f16Bytes(v float32) []byte {
	b := make([]byte, 2)
	binary.LittleEndian.PutUint16(b, vecops.F16Bits(v))
	return b
}

func f32ToF16(raw []byte) []byte {
	out := make([]byte, len(raw)/2)
	for i := 0; i < len(raw)/4; i++ {
		binary.LittleEndian.PutUint16(out[2*i:], vecops.F16Bits(math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))))
	}
	return out
}

func opName(op *milspec.Operation) string {
	if len(op.GetOutputs()) > 0 {
		return op.GetOutputs()[0].GetName()
	}
	return "?"
}

// findSiLU finds blocks.SiLU's x / (1 + exp(-x)) (mul by -1, exp, add 1, real_div) whose steps
// nothing else reads, to build it as x times sigmoid(x).
func (l *lowerer) findSiLU(block *milspec.Block, producer map[string]*milspec.Operation) {
	uses := map[string]int{}
	for _, op := range block.GetOperations() {
		for _, a := range op.GetInputs() {
			for _, b := range a.GetArguments() {
				if n := b.GetName(); n != "" {
					uses[n]++
				}
			}
		}
	}
	for _, o := range block.GetOutputs() {
		uses[o]++
	}
	arg := func(op *milspec.Operation, key string) string {
		a := op.GetInputs()[key]
		if a == nil || len(a.GetArguments()) != 1 {
			return ""
		}
		return a.GetArguments()[0].GetName()
	}
	isConst := func(op *milspec.Operation, key string, want float32) bool {
		if n := arg(op, key); n != "" {
			if _, ok := l.consts[l.resolve(n)]; !ok {
				return false // a value, not a constant: no SiLU (constOf would stop the lowering)
			}
		}
		c := l.constOf(op, key)
		if c == nil {
			return false
		}
		raw, shape := l.decode(c)
		return numel(shape) == 1 && len(raw) == 2 && vecops.F16Value(binary.LittleEndian.Uint16(raw)) == want
	}
	for _, div := range block.GetOperations() {
		if div.GetType() != "real_div" {
			continue
		}
		x, den := arg(div, "x"), arg(div, "y")
		add := producer[den]
		if x == "" || add == nil || add.GetType() != "add" || uses[den] != 1 {
			continue
		}
		var e string
		switch {
		case isConst(add, "y", 1):
			e = arg(add, "x")
		case isConst(add, "x", 1):
			e = arg(add, "y")
		}
		exp := producer[e]
		if exp == nil || exp.GetType() != "exp" || uses[e] != 1 {
			continue
		}
		neg := producer[arg(exp, "x")]
		silu := neg != nil && neg.GetType() == "mul" && uses[arg(exp, "x")] == 1
		if silu {
			switch {
			case arg(neg, "x") == x && isConst(neg, "y", -1):
			case arg(neg, "y") == x && isConst(neg, "x", -1):
			default:
				silu = false
			}
		}
		if !silu {
			// x / (1 + exp(z)) of another z, x sigmoid(-z): the HTP's exp of a large z is Inf and
			// its divide by 1 + Inf gave NaN, not 0 (SigLIP 2's tanh GELU, x / (1 + exp(-1.59577
			// (x + 0.044715 x³))): every picture's embedding NaN; PP-OCR's detector's binarization,
			// 1 / (1 + exp(-v)), ONNX's Sigmoid). Taking z at most 8 first left the exp Inf on the
			// HTP, and the exp form was 30 % off besides. A constant c takes the sigmoid's tanh
			// form (precise): ONNX's Sigmoids (SwiftF0's, Basic Pitch's, checked with the exp
			// form) keep their precision
			c, isC := l.consts[l.resolve(x)]
			es := expSigmoid{z: arg(exp, "x"), x: x, c: 1}
			if isC {
				raw, shape := l.decode(c)
				if numel(shape) != 1 || len(raw) != 2 {
					continue
				}
				es = expSigmoid{z: es.z, c: vecops.F16Value(binary.LittleEndian.Uint16(raw)), precise: true}
			}
			l.p.ImageRules = true
			l.expSigmoid[div.GetOutputs()[0].GetName()] = es
			for _, op := range []*milspec.Operation{exp, add} {
				l.skip[op.GetOutputs()[0].GetName()] = true
			}
			continue
		}
		l.silu[div.GetOutputs()[0].GetName()] = x
		for _, op := range []*milspec.Operation{neg, exp, add} {
			l.skip[op.GetOutputs()[0].GetName()] = true
		}
	}
}

// gatedMLP is w2 · (silu(w1 · x) · (w3 · x)) of int8 weights with ranges: its MIL values'
// names (x, the weights).
// GatedMLP, when true, builds the gated MLPs on integers through (findGatedMLP).
var GatedMLP = true

// gatedMLPRows is the fewest rows of a call whose gated MLPs are built on integers through: a
// part of LFM3-1.7B of 128 rows took 29.3 → 20.4 ms so, of 8 rows 4.0 → 4.6.
const gatedMLPRows = 64

type gatedMLP struct {
	x, w1, w3, w2 string
}

// findGatedMLP finds the gated MLPs (LFM3's, Qwen3's) whose three linears have int8 weights and
// ranges, and whose steps nothing else reads, to build them on 16 bit integers through: w1 and
// w3 out as integers, the gate's Sigmoid and products on them, into w2, one Dequantize after. On
// the HTP, 128 rows of LFM3-1.7B's MLP took 4.67 ms a layer with the gate in fp16 between
// Dequantize and Quantize, 1.38 so (internal/qnn TestMLPPaths); fewer rows than gatedMLPRows
// keep the fp16 gate.
func (l *lowerer) findGatedMLP(block *milspec.Block, producer map[string]*milspec.Operation) {
	if len(l.ranges) == 0 || !GatedMLP {
		return
	}
	uses := map[string]int{}
	for _, op := range block.GetOperations() {
		for _, a := range op.GetInputs() {
			for _, b := range a.GetArguments() {
				if n := b.GetName(); n != "" {
					uses[l.resolve(n)]++
				}
			}
		}
	}
	for _, o := range block.GetOutputs() {
		uses[l.resolve(o)]++
	}
	arg := func(op *milspec.Operation, key string) string {
		a := op.GetInputs()[key]
		if a == nil || len(a.GetArguments()) != 1 {
			return ""
		}
		return l.resolve(a.GetArguments()[0].GetName())
	}
	linear := func(name string) *milspec.Operation {
		op := producer[name]
		if op == nil || op.GetType() != "linear" || l.has(op, "bias") {
			return nil
		}
		return op
	}
	// int8 rows of a weight with ranges
	weight := func(op *milspec.Operation) (string, bool) {
		w := arg(op, "weight")
		q := producer[w]
		if _, ok := l.ranges[w]; !ok || q == nil || q.GetType() != "constexpr_blockwise_shift_scale" {
			return "", false
		}
		v := l.quantizedWeight(w, q)
		return w, v.bits == 8 && v.t.V2.DataType == qnn.DataTypeSFixed8
	}
	for _, l2 := range block.GetOperations() {
		if l2.GetType() != "linear" || l.has(l2, "bias") {
			continue
		}
		mn := arg(l2, "x")
		mul := producer[mn]
		if mul == nil || mul.GetType() != "mul" || uses[mn] != 1 {
			continue
		}
		s, c := arg(mul, "x"), arg(mul, "y")
		if _, ok := l.silu[s]; !ok {
			s, c = c, s
		}
		x1, ok := l.silu[s]
		if !ok || uses[s] != 1 || uses[c] != 1 || uses[x1] != 2 { // x1: the silu's sigmoid and its product
			continue
		}
		l1, l3 := linear(x1), linear(c)
		if l1 == nil || l3 == nil || arg(l1, "x") != arg(l3, "x") {
			continue
		}
		if sh := shapeOf(l1.GetOutputs()[0].GetType()); numel(sh)/sh[len(sh)-1] < gatedMLPRows {
			continue // a step's few rows: as fast or faster with the gate in fp16
		}
		w1, ok1 := weight(l1)
		w3, ok3 := weight(l3)
		w2, ok2 := weight(l2)
		if !ok1 || !ok2 || !ok3 {
			continue
		}
		l.mlp[l2.GetOutputs()[0].GetName()] = gatedMLP{x: arg(l1, "x"), w1: w1, w3: w3, w2: w2}
		for _, n := range []string{x1, c, s, mn} {
			l.skip[n] = true
		}
	}
}

// gatedMLP builds an MLP findGatedMLP found as the value name (w2's output).
func (l *lowerer) gatedMLP(name string, shape []int, m gatedMLP, set func(*qnn.Tensor)) {
	x := l.value(m.x)
	w1, w3, w2 := l.qw[m.w1], l.qw[m.w3], l.qw[m.w2]
	r1, r3, r2 := l.ranges[m.w1], l.ranges[m.w3], l.ranges[m.w2]
	k, n := w1.shape[1], w1.shape[0]
	rows := numel(x.shape) / k
	x2 := x.t
	if len(x.shape) != 2 {
		x2 = l.tmp(name+"__x", []int{rows, k})
		l.node("Reshape", nil, []*qnn.Tensor{x.t}, x2)
	}
	quantize := func(w string, r float32) *qnn.Tensor {
		xq := l.u16(name+"__xq_"+w, []int{rows, k}, r)
		l.node("Quantize", nil, []*qnn.Tensor{x2}, xq)
		return xq
	}
	xq1 := quantize("w1", r1.In)
	xq3 := xq1
	if r3.In != r1.In {
		xq3 = quantize("w3", r3.In)
	}
	a := l.u16(name+"__w1", []int{rows, n}, r1.Out)
	l.node("FullyConnected", nil, []*qnn.Tensor{xq1, w1.t}, a)
	c := l.u16(name+"__w3", []int{rows, n}, r3.Out)
	l.node("FullyConnected", nil, []*qnn.Tensor{xq3, w3.t}, c)
	sg, err := l.g.Tensor(qnn.TensorSpec{Name: fmt.Sprintf("%s__sigmoid_%d", name, l.n), Type: qnn.TensorNative, DataType: qnn.DataTypeUFix16, Dims: dims([]int{rows, n}),
		Block: &qnn.BlockQuant{Encoding: qnn.EncodingScaleOffset, Scales: []float32{1.0 / 65536}}})
	l.check(err)
	l.node("Sigmoid", nil, []*qnn.Tensor{a}, sg)
	si := l.u16(name+"__silu", []int{rows, n}, r1.Out) // silu(a) lies in [-0.28, a]
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{a, sg}, si)
	h := l.u16(name+"__gate", []int{rows, n}, r2.In)
	l.node("ElementWiseMultiply", nil, []*qnn.Tensor{si, c}, h)
	yq := l.u16(name+"__yq", []int{rows, w2.shape[0]}, r2.Out)
	l.node("FullyConnected", nil, []*qnn.Tensor{h, w2.t}, yq)
	var y *qnn.Tensor
	if len(shape) == 2 {
		y = l.out(name, shape)
	} else {
		y = l.tmp(name+"__y", []int{rows, w2.shape[0]})
	}
	l.node("Dequantize", nil, []*qnn.Tensor{yq}, y)
	l.p.Ops["mlps a16w8"]++
	if len(shape) != 2 {
		t := l.out(name, shape)
		l.node("Reshape", nil, []*qnn.Tensor{y}, t)
		y = t
	}
	set(y)
}

// ConvTaps, when true, builds a sum of shifted taps (findConvTaps) as one DepthWiseConv2d.
var ConvTaps = true

// convTaps is a short convolution written as taps: sum over i of x[:, i:i+L, :] * w_i, as
// LFM3's (llm "conv": "taps"); filter holds w_i for i = 0 to k-1, fp16, [k, 1, 1, channels].
type convTaps struct {
	x      string
	k, c   int
	filter []byte
}

// findConvTaps finds the sums of shifted taps of one value, each tap a slice of it along the
// sequence times a constant of a channel, and the sum's steps nothing else reads, to build each
// as one DepthWiseConv2d: on the HTP, LFM3-1.7B's 7 taps over 128 rows were 7 slices, 7
// products and 6 sums, about 1 ms a layer.
func (l *lowerer) findConvTaps(block *milspec.Block, producer map[string]*milspec.Operation) {
	if !ConvTaps {
		return
	}
	uses := map[string]int{}
	for _, op := range block.GetOperations() {
		for _, a := range op.GetInputs() {
			for _, b := range a.GetArguments() {
				if n := b.GetName(); n != "" {
					uses[l.resolve(n)]++
				}
			}
		}
	}
	for _, o := range block.GetOutputs() {
		uses[l.resolve(o)]++
	}
	arg := func(op *milspec.Operation, key string) string {
		a := op.GetInputs()[key]
		if a == nil || len(a.GetArguments()) != 1 {
			return ""
		}
		return l.resolve(a.GetArguments()[0].GetName())
	}
	type tap struct {
		x     string
		off   int
		w     []byte
		steps []string
	}
	// term reads a tap: mul(slice(x) along axis 1, a constant of the channels)
	term := func(name string) (tap, bool) {
		mul := producer[name]
		if mul == nil || mul.GetType() != "mul" || uses[name] != 1 {
			return tap{}, false
		}
		for _, pair := range [][2]string{{"x", "y"}, {"y", "x"}} {
			sn := arg(mul, pair[0])
			sl := producer[sn]
			if sl == nil || sl.GetType() != "slice_by_index" || uses[sn] != 1 {
				continue
			}
			c := l.maybeConst(mul, pair[1])
			if c == nil {
				continue
			}
			raw, wshape := l.decode(c)
			x := arg(sl, "x")
			xshape := l.shapeOf(producer, x)
			if len(xshape) != 3 || xshape[0] != 1 || numel(wshape) != xshape[2] {
				continue
			}
			out := shapeOf(sl.GetOutputs()[0].GetType())
			b, ok := l.sliceBegin(sl, xshape, out)
			if !ok {
				continue
			}
			return tap{x: x, off: b, w: raw, steps: []string{name, sn}}, true
		}
		return tap{}, false
	}
	var collect func(name string, top bool) ([]tap, []string, bool)
	collect = func(name string, top bool) ([]tap, []string, bool) {
		op := producer[name]
		if op != nil && op.GetType() == "add" && (top || uses[name] == 1) {
			a, sa, ok1 := collect(arg(op, "x"), false)
			b, sb, ok2 := collect(arg(op, "y"), false)
			if !ok1 || !ok2 {
				return nil, nil, false
			}
			steps := append(append(sa, sb...), name)
			return append(a, b...), steps, true
		}
		t, ok := term(name)
		if !ok {
			return nil, nil, false
		}
		return []tap{t}, t.steps, true
	}
	for _, op := range block.GetOperations() {
		if op.GetType() != "add" {
			continue
		}
		name := op.GetOutputs()[0].GetName()
		taps, steps, ok := collect(name, true)
		if !ok || len(taps) < 2 {
			continue
		}
		x, k := taps[0].x, len(taps)
		xshape := l.shapeOf(producer, x)
		out := shapeOf(op.GetOutputs()[0].GetType())
		if len(out) != 3 || out[1]+k-1 != xshape[1] {
			continue
		}
		c := xshape[2]
		filter := make([]byte, 2*k*c)
		seen := make([]bool, k)
		good := true
		for _, t := range taps {
			if t.x != x || t.off < 0 || t.off >= k || seen[t.off] {
				good = false
				break
			}
			seen[t.off] = true
			copy(filter[2*t.off*c:2*(t.off+1)*c], t.w)
		}
		if !good {
			continue
		}
		l.taps[name] = convTaps{x: x, k: k, c: c, filter: filter}
		for _, n := range steps {
			if n != name {
				l.skip[n] = true
			}
		}
	}
}

// shapeOf is the MIL shape of the value name: an operation's output.
func (l *lowerer) shapeOf(producer map[string]*milspec.Operation, name string) []int {
	if op := producer[name]; op != nil {
		return shapeOf(op.GetOutputs()[0].GetType())
	}
	if v, ok := l.vals[name]; ok {
		return v.shape
	}
	return nil // a function input: not looked for
}

// sliceBegin is where along axis 1 a slice_by_index of x (shape xshape) to out begins when it
// takes a run of rows whole (all of the other axes, stride 1, no squeeze).
func (l *lowerer) sliceBegin(op *milspec.Operation, xshape, out []int) (int, bool) {
	n := len(xshape)
	if len(out) != n {
		return 0, false
	}
	one := make([]int64, n)
	for i := range one {
		one[i] = 1
	}
	begin, end, stride := l.ints(op, "begin"), l.ints(op, "end"), l.ints(op, "stride", one...)
	bm, em, sq := l.bools(op, "begin_mask", n), l.bools(op, "end_mask", n), l.bools(op, "squeeze_mask", n)
	at := 0
	for i := 0; i < n; i++ {
		d := int64(xshape[i])
		b, e := begin[i], end[i]
		if bm[i] {
			b = 0
		}
		if em[i] {
			e = d
		}
		if b < 0 {
			b += d
		}
		if e < 0 {
			e += d
		}
		b, e = min(max(b, 0), d), min(max(e, 0), d)
		if stride[i] != 1 || sq[i] || int(e-b) != out[i] {
			return 0, false
		}
		if i == 1 {
			at = int(b)
		} else if b != 0 || e != d {
			return 0, false
		}
	}
	return at, true
}

// convTaps builds a sum of shifted taps (findConvTaps) as the value name: x [1, L+k-1, c] as
// NHWC [1, L+k-1, 1, c] through a DepthWiseConv2d of [k, 1, 1, c], no padding.
func (l *lowerer) convTaps(name string, shape []int, c convTaps, set func(*qnn.Tensor)) {
	x := l.value(c.x)
	h := x.shape[1]
	x4 := l.tmp(name+"__x", []int{1, h, 1, c.c})
	l.node("Reshape", nil, []*qnn.Tensor{x.t}, x4)
	f := l.tensor(name+"__filter", qnn.TensorStatic, []int{c.k, 1, 1, c.c}, c.filter)
	stride, err := l.g.ParamU32s("stride", name+"__stride", []uint32{1, 1})
	l.check(err)
	pad, err := l.g.ParamU32sShaped("pad_amount", name+"__pad", []uint32{2, 2}, []uint32{0, 0, 0, 0})
	l.check(err)
	y4 := l.tmp(name+"__y", []int{1, h - c.k + 1, 1, c.c})
	l.node("DepthWiseConv2d", []qnn.Param{stride, pad}, []*qnn.Tensor{x4, f}, y4)
	l.p.Ops["conv taps"]++
	t := l.out(name, shape)
	l.node("Reshape", nil, []*qnn.Tensor{y4}, t)
	set(t)
}

type rmsNorm struct {
	x   string
	eps float32
}

// findRMSNorm finds a * rsqrt(reduce_mean(a * a, last axis, keep_dims) + eps) whose steps
// nothing else reads, to build it as one RmsNorm (with unit gamma; the weight's mul stays).
func (l *lowerer) findRMSNorm(block *milspec.Block, producer map[string]*milspec.Operation) {
	uses := map[string]int{}
	for _, op := range block.GetOperations() {
		for _, a := range op.GetInputs() {
			for _, b := range a.GetArguments() {
				if n := b.GetName(); n != "" {
					uses[n]++
				}
			}
		}
	}
	for _, o := range block.GetOutputs() {
		uses[o]++
	}
	arg := func(op *milspec.Operation, key string) string {
		a := op.GetInputs()[key]
		if a == nil || len(a.GetArguments()) != 1 {
			return ""
		}
		return a.GetArguments()[0].GetName()
	}
	for _, mul := range block.GetOperations() {
		if mul.GetType() != "mul" {
			continue
		}
		for _, k := range [][2]string{{"x", "y"}, {"y", "x"}} {
			a, r := arg(mul, k[0]), arg(mul, k[1])
			rs := producer[r]
			if a == "" || rs == nil || rs.GetType() != "rsqrt" || uses[r] != 1 {
				continue
			}
			ms := producer[arg(rs, "x")]
			if ms == nil || ms.GetType() != "reduce_mean" || uses[arg(rs, "x")] != 1 || !l.boolean(ms, "keep_dims") {
				continue
			}
			axes := l.ints(ms, "axes")
			shape := shapeOf(mul.GetOutputs()[0].GetType())
			if len(axes) != 1 || (axes[0] != -1 && int(axes[0]) != len(shape)-1) {
				continue
			}
			sq := producer[arg(ms, "x")]
			if sq == nil || sq.GetType() != "mul" || uses[arg(ms, "x")] != 1 || arg(sq, "x") != a || arg(sq, "y") != a {
				continue
			}
			l.rms[mul.GetOutputs()[0].GetName()] = rmsNorm{x: a, eps: l.float(rs, "epsilon", 1e-12)}
			for _, op := range []*milspec.Operation{sq, ms, rs} {
				l.skip[op.GetOutputs()[0].GetName()] = true
			}
			if l.rootDivide {
				// a = x / (max|x| + c), the blocks' guard of fp16's sums of squares: divided by
				// the root twice (RootDivide)
				if div, ok := absScaled(a, producer, uses, arg); ok {
					l.rootDiv[div.GetOutputs()[0].GetName()] = true
				}
			}
			break
		}
	}
}

// absScaled finds a = real_div(x, add(reduce_max(abs(x)), c)) that nothing but the norm reads (a
// three times: its square's two inputs and the norm's product), and returns the division.
func absScaled(a string, producer map[string]*milspec.Operation, uses map[string]int, arg func(*milspec.Operation, string) string) (*milspec.Operation, bool) {
	div := producer[a]
	if div == nil || div.GetType() != "real_div" || uses[a] != 3 {
		return nil, false
	}
	x, den := arg(div, "x"), arg(div, "y")
	add := producer[den]
	if x == "" || add == nil || add.GetType() != "add" {
		return nil, false
	}
	for _, k := range []string{"x", "y"} {
		if mx := producer[arg(add, k)]; mx != nil && mx.GetType() == "reduce_max" {
			if abs := producer[arg(mx, "x")]; abs != nil && abs.GetType() == "abs" && arg(abs, "x") == x {
				return div, true
			}
		}
	}
	return nil, false
}

// qparts reads a constexpr_blockwise_shift_scale (the symmetric intN formats): its codes, one a
// byte, their bits and shape, and the fp16 scales with their shape (one a block along the last axis).
func (l *lowerer) qparts(op *milspec.Operation) (codes []int8, bits uint32, shape []int, scales []float32, sshape []int) {
	if l.has(op, "offset") {
		l.fail("%s: quantized weights with an offset are not lowered (the intN formats are symmetric)", opName(op))
	}
	data, scale := l.constOf(op, "data"), l.constOf(op, "scale")
	if data == nil || scale == nil || data.GetBlobFileValue() == nil {
		l.fail("%s: data and scale must be constants in the weight file", opName(op))
	}
	shape, sshape = shapeOf(data.GetType()), shapeOf(scale.GetType())
	bt, raw, err := mlpackage.ReadBlob(l.weights, data.GetBlobFileValue().GetOffset())
	l.check(err)
	n := numel(shape)
	codes = make([]int8, n)
	switch bt {
	case mlpackage.BlobInt8:
		bits = 8
		for i := range codes {
			codes[i] = int8(raw[i])
		}
	case mlpackage.BlobInt4:
		bits = 4
		for i := range codes {
			nib := raw[i/2] >> (4 * (i % 2)) & 15 // the low nibble first
			codes[i] = int8(nib<<4) >> 4
		}
	default:
		l.fail("%s: codes of blob type %d are not lowered", opName(op), bt)
	}
	sraw, _ := l.decode(scale)
	scales = make([]float32, len(sraw)/2)
	for i := range scales {
		scales[i] = vecops.F16Value(binary.LittleEndian.Uint16(sraw[2*i:]))
	}
	if len(sshape) != len(shape) {
		l.fail("%s: data %v and scale %v", opName(op), shape, sshape)
	}
	for i := 0; i < len(shape)-1; i++ {
		if sshape[i] != shape[i] {
			l.fail("%s: scales over blocks of %d rows; only blocks along the last axis are lowered", opName(op), shape[i]/sshape[i])
		}
	}
	return codes, bits, shape, scales, sshape
}

// quantizedWeight is a linear's weight [out, in] in int8 or int4 with a scale a row, as the HTP's
// FullyConnected takes it with fp16 activations (AXIS_SCALE_OFFSET for 8 bits,
// BW_AXIS_SCALE_OFFSET for 4); scales over blocks of a row the HTP's driver does not take
// (docs/design/quantization.md), so such a weight is dequantized to fp16.
func (l *lowerer) quantizedWeight(name string, op *milspec.Operation) *value {
	if v, ok := l.qw[name]; ok {
		return v
	}
	codes, bits, shape, scales, sshape := l.qparts(op)
	if len(shape) != 2 || sshape[1] != 1 {
		v := l.value(name)
		l.qw[name] = v
		return v
	}
	enc := uint32(qnn.EncodingAxis)
	if bits != 8 {
		enc = qnn.EncodingBwAxis
	}
	data := make([]byte, len(codes))
	for i, c := range codes {
		data[i] = byte(c)
	}
	t, err := l.g.Tensor(qnn.TensorSpec{Name: name, Type: qnn.TensorStatic, DataType: qnn.DataTypeSFixed8, Dims: dims(shape), Data: data,
		Block: &qnn.BlockQuant{Encoding: enc, Bits: bits, Scales: scales}})
	l.check(err)
	v := &value{t: t, shape: shape, bits: int(bits)}
	l.qw[name] = v
	l.p.Ops["weights int"+fmt.Sprint(bits)]++
	return v
}

// dequantized is a constexpr_blockwise_shift_scale's value in fp16, for a reader other than a
// linear's weight.
func (l *lowerer) dequantized(name string, op *milspec.Operation) *value {
	codes, _, shape, scales, sshape := l.qparts(op)
	last, blocks := shape[len(shape)-1], sshape[len(sshape)-1]
	per := last / blocks
	raw := make([]byte, 2*len(codes))
	for i, c := range codes {
		row, col := i/last, i%last
		s := scales[row*blocks+col/per]
		binary.LittleEndian.PutUint16(raw[2*i:], vecops.F16Bits(float32(c)*s))
	}
	return &value{t: l.tensor(name, qnn.TensorStatic, shape, raw), shape: shape}
}

// reduced is how many values of shape a reduction over axes takes together.
func reduced(shape []int, axes []uint32) int {
	n := 1
	for _, a := range axes {
		if int(a) < len(shape) {
			n *= shape[a]
		}
	}
	return n
}

// expSigmoid is c / (1 + exp(z)), or x / (1 + exp(z)) of a value x: z's name, c, x's name.
type expSigmoid struct {
	z, x    string
	c       float32
	precise bool // the sigmoid's tanh form
}

// ScaledScores, when false, leaves the scores' scale where the program has it (TestImageRulesLeaveOthers).
var ScaledScores = true

// findScaledScores finds softmax(mul(matmul(x, y), c)) of a constant c, whose multiply nothing
// else reads, to put c on x (scoreScale): the multiply of EfficientSAM's encoder's 3 × 4096 × 4096
// scores, 430 → 407 ms the encoder (the queries' 3 × 4096 × 64 cost nothing) (MOSS-SoundEffect's DiT
// took the same in its builder, sfx.scaledQueries). An image model's rule.
func (l *lowerer) findScaledScores(block *milspec.Block, producer map[string]*milspec.Operation) {
	if !ScaledScores {
		return
	}
	uses := map[string]int{}
	for _, op := range block.GetOperations() {
		for _, a := range op.GetInputs() {
			for _, b := range a.GetArguments() {
				if n := b.GetName(); n != "" {
					uses[n]++
				}
			}
		}
	}
	for _, o := range block.GetOutputs() {
		uses[o]++
	}
	arg := func(op *milspec.Operation, key string) string {
		a := op.GetInputs()[key]
		if a == nil || len(a.GetArguments()) != 1 {
			return ""
		}
		return a.GetArguments()[0].GetName()
	}
	scalar := func(name string) (float32, bool) {
		c, ok := l.consts[l.resolve(name)]
		if !ok {
			return 0, false
		}
		raw, shape := l.decode(c)
		if numel(shape) != 1 || len(raw) != 2 {
			return 0, false
		}
		return vecops.F16Value(binary.LittleEndian.Uint16(raw)), true
	}
	for _, sm := range block.GetOperations() {
		if sm.GetType() != "softmax" {
			continue
		}
		in := arg(sm, "x")
		mul := producer[in]
		if mul == nil || mul.GetType() != "mul" || uses[in] != 1 || l.outName[in] != "" {
			continue
		}
		v, c, ok := arg(mul, "x"), float32(0), false
		if c, ok = scalar(arg(mul, "y")); !ok {
			v = arg(mul, "y")
			if c, ok = scalar(arg(mul, "x")); !ok {
				continue
			}
		}
		mm := producer[v]
		if mm == nil || mm.GetType() != "matmul" || uses[v] != 1 || l.outName[v] != "" {
			continue
		}
		l.p.ImageRules = true
		l.scoreScale[v] = c
		l.alias[in] = v
		l.skip[in] = true
	}
}

// findStreamCopies finds mul(reshape(concat(v, v, ..., v) on the last axis) to (1, s, n, d),
// w (1, s, n, 1)) whose concat and reshape nothing else reads (Qwen4-MoE's gated residual adding a
// block's output to its streams with their weights), to build it as v (1, s, 1, d) times w,
// broadcast (StreamsBroadcast).
func (l *lowerer) findStreamCopies(block *milspec.Block, producer map[string]*milspec.Operation) {
	if !l.streams {
		return
	}
	uses := map[string]int{}
	for _, op := range block.GetOperations() {
		for _, a := range op.GetInputs() {
			for _, b := range a.GetArguments() {
				if n := b.GetName(); n != "" {
					uses[n]++
				}
			}
		}
	}
	for _, o := range block.GetOutputs() {
		uses[o]++
	}
	arg := func(op *milspec.Operation, key string) string {
		a := op.GetInputs()[key]
		if a == nil || len(a.GetArguments()) != 1 {
			return ""
		}
		return a.GetArguments()[0].GetName()
	}
	for _, mul := range block.GetOperations() {
		if mul.GetType() != "mul" {
			continue
		}
		shape := shapeOf(mul.GetOutputs()[0].GetType())
		r := arg(mul, "x")
		rs := producer[r]
		if len(shape) != 4 || rs == nil || rs.GetType() != "reshape" || uses[r] != 1 {
			continue
		}
		if ys := producer[arg(mul, "y")]; ys == nil || !equal(shapeOf(ys.GetOutputs()[0].GetType()), []int{shape[0], shape[1], shape[2], 1}) {
			continue
		}
		c := arg(rs, "x")
		cc := producer[c]
		if cc == nil || cc.GetType() != "concat" || uses[c] != 1 || l.boolean(cc, "interleave") {
			continue
		}
		cshape := shapeOf(cc.GetOutputs()[0].GetType())
		if ax := l.ints(cc, "axis"); len(ax) != 1 || (ax[0] != -1 && int(ax[0]) != len(cshape)-1) {
			continue
		}
		vals := cc.GetInputs()["values"].GetArguments()
		if len(vals) != shape[2] || len(cshape) != 3 || cshape[1] != shape[1] || cshape[2] != shape[2]*shape[3] {
			continue
		}
		v := vals[0].GetName()
		same := v != ""
		for _, a := range vals {
			same = same && a.GetName() == v
		}
		if !same {
			continue
		}
		l.streamCopies[mul.GetOutputs()[0].GetName()] = v
		l.skip[r], l.skip[c] = true, true
	}
}
