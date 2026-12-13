//go:build arm64 || amd64

package qnnlower

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	mlspec "github.com/shibukawa/bonsaiai/internal/mlspec"
	"github.com/shibukawa/bonsaiai/internal/qnn"
)

// Model is a .mlpackage built and finalized on the HTP, run as a decode.Program.
type Model struct {
	Program  *Program
	Finalize time.Duration // QnnGraph_finalize: HNRD's compile
	ctx      *qnn.Context
	g        *qnn.Graph
	in, out  map[string][]byte
}

// OpenPackage builds the main function of the .mlpackage at path in a new context of b and
// finalizes it. extra are MIL values to output as well (Lower).
func OpenPackage(b *qnn.Backend, path string, extra ...string) (*Model, error) {
	m, err := mlpackage.ReadModel(path)
	if err != nil {
		return nil, err
	}
	fn := m.GetMlProgram().GetFunctions()["main"]
	if fn == nil {
		return nil, errors.New("qnnlower: no main function")
	}
	f, err := os.Open(filepath.Join(path, "Data", "com.apple.CoreML", "weights", "weight.bin"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	ctx, err := b.NewContext()
	if err != nil {
		return nil, err
	}
	g, err := ctx.NewGraph("main", graphConfigs(optimizationOf(m))...)
	if err != nil {
		ctx.Close()
		return nil, err
	}
	ranges, err := readRanges(path)
	if err != nil {
		ctx.Close()
		return nil, err
	}
	p, err := lower(g, fn, f, ranges, rulesOf(m), extra...)
	if err != nil {
		ctx.Close()
		return nil, err
	}
	start := time.Now()
	finalize := g.Finalize
	if FinalizeProfile != nil {
		finalize = func() error { return g.FinalizeProfiled(FinalizeProfile) }
	}
	if err := finalize(); err != nil {
		ctx.Close()
		return nil, fmt.Errorf("qnnlower: %s: %w", path, err)
	}
	md := &Model{Program: p, Finalize: time.Since(start), ctx: ctx, g: g, in: map[string][]byte{}, out: map[string][]byte{}}
	for name, sh := range p.InShape {
		md.in[name] = make([]byte, 2*numel(sh))
	}
	for name, sh := range p.OutShape {
		md.out[name] = make([]byte, 2*numel(sh))
	}
	return md, nil
}

func fp16Graph() qnn.HTPGraphConfig {
	c := qnn.HTPGraphConfig{Option: qnn.HTPGraphPrecision}
	c.U[0] = qnn.PrecisionFloat16
	return c
}

func (m *Model) run() error { return m.Execute(m.in, m.out) }

// Close frees the context.
func (m *Model) Close() error { return m.ctx.Close() }

// ioBytes is the size of the inputs and outputs a run copies.
func (m *Model) ioBytes() int {
	n := 0
	for _, b := range m.in {
		n += len(b)
	}
	for _, b := range m.out {
		n += len(b)
	}
	return n
}

// Meta describes a built model's inputs and outputs, saved with its context binary so that the
// binary runs without the MIL program.
type Meta struct {
	Inputs, Outputs []TensorMeta
	Ops             map[string]int
	// ImageRules is the ImageRulesVersion the graph was built with when it took an image
	// model's rules (Program.ImageRules), 0 when it took none.
	ImageRules int `json:",omitempty"`
}

// TensorMeta is one application tensor of the graph.
type TensorMeta struct {
	Name string
	ID   uint32
	Dims []int
}

// Meta returns the description of the model's inputs and outputs.
func (m *Model) Meta() Meta {
	md := Meta{Ops: m.Program.Ops}
	if m.Program.ImageRules {
		md.ImageRules = ImageRulesVersion
	}
	for name, t := range m.Program.Inputs {
		md.Inputs = append(md.Inputs, TensorMeta{Name: name, ID: t.V2.ID, Dims: m.Program.InShape[name]})
	}
	for name, t := range m.Program.Outputs {
		md.Outputs = append(md.Outputs, TensorMeta{Name: name, ID: t.V2.ID, Dims: m.Program.OutShape[name]})
	}
	return md
}

// Binary serializes the model's finalized context.
func (m *Model) Binary() ([]byte, error) { return m.ctx.Binary() }

// LoadBinary reads back a context binary of a model with its Meta.
func LoadBinary(b *qnn.Backend, bin []byte, meta Meta) (*Model, error) {
	ctx, err := b.LoadContext(bin)
	if err != nil {
		return nil, err
	}
	g, err := ctx.Retrieve("main")
	if err != nil {
		ctx.Close()
		return nil, err
	}
	p := &Program{Inputs: map[string]*qnn.Tensor{}, Outputs: map[string]*qnn.Tensor{},
		InShape: map[string][]int{}, OutShape: map[string][]int{}, Ops: meta.Ops}
	m := &Model{Program: p, ctx: ctx, g: g, in: map[string][]byte{}, out: map[string][]byte{}}
	for _, t := range meta.Inputs {
		p.Inputs[t.Name] = qnn.TensorRef(t.ID, t.Name, qnn.TensorAppWrite, qnn.DataTypeFloat16, dims(t.Dims))
		p.InShape[t.Name] = t.Dims
		m.in[t.Name] = make([]byte, 2*numel(t.Dims))
	}
	for _, t := range meta.Outputs {
		p.Outputs[t.Name] = qnn.TensorRef(t.ID, t.Name, qnn.TensorAppRead, qnn.DataTypeFloat16, dims(t.Dims))
		p.OutShape[t.Name] = t.Dims
		m.out[t.Name] = make([]byte, 2*numel(t.Dims))
	}
	return m, nil
}

// NewShared allocates shared memory (qnn.Shared) for the input or output name, registered with
// the model's context: a run reads or writes it in place (ExecuteShared).
func (m *Model) NewShared(name string) (*qnn.Shared, error) {
	sh, ok := m.Program.InShape[name]
	if !ok {
		if sh, ok = m.Program.OutShape[name]; !ok {
			return nil, fmt.Errorf("qnnlower: no input or output %s", name)
		}
	}
	return m.ctx.NewShared(qnn.DataTypeFloat16, dims(sh))
}

// RegisterShared registers the shared memory s (another model's) for the input or output name
// of the model, so that a run reads or writes it in place too.
func (m *Model) RegisterShared(name string, s *qnn.Shared) (*qnn.Shared, error) {
	sh, ok := m.Program.InShape[name]
	if !ok {
		if sh, ok = m.Program.OutShape[name]; !ok {
			return nil, fmt.Errorf("qnnlower: no input or output %s", name)
		}
	}
	return s.Register(m.ctx, qnn.DataTypeFloat16, dims(sh))
}

// ExecuteShared is Execute with some inputs and outputs in shared memory of the model's
// (NewShared) in place of buffers.
func (m *Model) ExecuteShared(in, out map[string][]byte, shared map[string]*qnn.Shared) error {
	ins := make([]qnn.Tensor, 0, len(in)+len(shared))
	outs := make([]qnn.Tensor, 0, len(out)+len(shared))
	for name, buf := range in {
		t, ok := m.Program.Inputs[name]
		if !ok {
			return fmt.Errorf("qnnlower: no input %s", name)
		}
		c := *t
		c.SetBuffer(buf)
		ins = append(ins, c)
	}
	for name, buf := range out {
		t, ok := m.Program.Outputs[name]
		if !ok {
			return fmt.Errorf("qnnlower: no output %s", name)
		}
		c := *t
		c.SetBuffer(buf)
		outs = append(outs, c)
	}
	for name, s := range shared {
		if t, ok := m.Program.Inputs[name]; ok {
			c := *t
			c.SetShared(s)
			ins = append(ins, c)
		} else if t, ok := m.Program.Outputs[name]; ok {
			c := *t
			c.SetShared(s)
			outs = append(outs, c)
		} else {
			return fmt.Errorf("qnnlower: no input or output %s", name)
		}
	}
	return m.g.Execute(ins, outs)
}

// Execute runs the graph with the named buffers (fp16 bytes) as its inputs and outputs.
func (m *Model) Execute(in, out map[string][]byte) error {
	ins := make([]qnn.Tensor, 0, len(in))
	for name, buf := range in {
		t, ok := m.Program.Inputs[name]
		if !ok {
			return fmt.Errorf("qnnlower: no input %s", name)
		}
		c := *t
		c.SetBuffer(buf)
		ins = append(ins, c)
	}
	outs := make([]qnn.Tensor, 0, len(out))
	for name, buf := range out {
		t, ok := m.Program.Outputs[name]
		if !ok {
			return fmt.Errorf("qnnlower: no output %s", name)
		}
		c := *t
		c.SetBuffer(buf)
		outs = append(outs, c)
	}
	return m.g.Execute(ins, outs)
}

// FinalizeProfile, when not nil, is the profile the graphs built are finalized with, so that the
// HTP reports their operations' times (qnn.Profile, ProfileDetailed; for measuring).
var FinalizeProfile *qnn.Profile

// ExecuteProfiled runs the model's own buffers (Run) with the profile p.
func (m *Model) ExecuteProfiled(p *qnn.Profile) error {
	var ins, outs []qnn.Tensor
	for name, buf := range m.in {
		c := *m.Program.Inputs[name]
		c.SetBuffer(buf)
		ins = append(ins, c)
	}
	for name, buf := range m.out {
		c := *m.Program.Outputs[name]
		c.SetBuffer(buf)
		outs = append(outs, c)
	}
	return m.g.ExecuteProfiled(ins, outs, p)
}

// Optimization, when not 0, is the HTP compiler's optimization level for the graphs built
// (QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG: 1 a fast compile, 3 the most).
var Optimization int

// VTCMMB, when not 0, is the VTCM the graphs built may use, in MB (QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE):
// a driver compiling for its own HTP takes the device's, an offline compile (qnn.API.NewOfflineBackend)
// a default of its own unless told.
var VTCMMB int

// MetaOptimization is the metadata of a program that names its own optimization level, in place
// of Optimization: an image model's VAE, whose convolutions over a megapixel took 22 minutes to
// compile at 3 (FLUX.2 klein's first five stages at 1024 x 1024 on a Snapdragon X2 Plus), compiles
// at 1 (flux2klein.ConvertQNN). Its compile cache key takes it (RulesKey).
const MetaOptimization = "com.github.shibukawa.bonsaiai.qnn.opt"

// optimizationOf is the optimization level of m's graph: its MetaOptimization, else Optimization.
func optimizationOf(m *mlspec.Model) int {
	if v, err := strconv.Atoi(m.GetDescription().GetMetadata().GetUserDefined()[MetaOptimization]); err == nil && v > 0 {
		return v
	}
	return Optimization
}

func graphConfigs(opt int) []qnn.HTPGraphConfig {
	cfgs := []qnn.HTPGraphConfig{fp16Graph()}
	if opt != 0 {
		// QnnHtpGraph_OptimizationOption_t: the type, then its value as a float
		c := qnn.HTPGraphConfig{Option: qnn.HTPGraphOptimization}
		c.U[0] = 3 | uint64(math.Float32bits(float32(opt)))<<32
		cfgs = append(cfgs, c)
	}
	if VTCMMB != 0 {
		c := qnn.HTPGraphConfig{Option: qnn.HTPGraphVTCMSizeMB}
		c.U[0] = uint64(VTCMMB)
		cfgs = append(cfgs, c)
	}
	return append(cfgs, extraGraphConfigs...)
}

// extraGraphConfigs are more configs of the graphs built (tests).
var extraGraphConfigs []qnn.HTPGraphConfig

// RootDivide are the architectures (the programs' metadata com.github.shibukawa.bonsaiai.arch)
// whose norms' guard, x / (max|x| + c) (internal/llm/blocks: fp16's sums of squares), is lowered
// as x · rsqrt(d) · rsqrt(d). The HTP divides a program of 128 rows by the reciprocal of d, which
// for gpt-oss-20b's residual (41540 on a prompt's first token, layer 6's experts' output) is
// below fp16's normal range: the row became NaN, wrote NaN into the caches, and the answers were
// tokens repeated (a Snapdragon X2 Plus; from about 20000 on, internal/qnn/qnnlower
// TestPartsAgainstCPU BONSAIAI_TEST_QNN_PARTS_OUTLIER). Other architectures' are lowered as they
// were, their compiled programs unchanged.
var RootDivide = map[string]bool{"gptoss": true}

// ExpFloor are the architectures whose exps take max(x, -64), the same in fp16. The HTP's exp
// gives NaN or Inf for x of about -1e4 and below (-9900, -10030 and -12000 all did; -5000 not):
// the attention's scores masked by -1e4, less their row's largest, reach it once the scores are
// large. gpt-oss's did (q and k of 4 and 20, BONSAIAI_TEST_QNN_PARTS_QK), and Gemma 4's, whose
// scores are not scaled (its queries and keys normed instead): a row's l and o NaN, and the
// answer with them (internal/llm/gemma4 TestQNNPaged, internal/qnn/qnnlower TestPartsAgainstCPU with BONSAIAI_TEST_QNN_PARTS_INPUTS).
// Qwen4-MoE's too: its Gated DeltaNet's decay exp(G), G of layer 1 down to -112.9 on a token,
// came out Inf in a head, and the recurrent state and the answer with it (TestPartsAgainstCPU,
// 2026-12-08). Qwen3.5's (FrogNano-4B) has the same Gated DeltaNet.
// Other architectures' are lowered as they were, their compiled programs unchanged.
var ExpFloor = map[string]bool{"gptoss": true, "gemma4": true, "qwen4moe": true, "qwen35": true}

// StreamsBroadcast are the architectures whose copies of a value times a weight per copy
// (findStreamCopies: Qwen4-MoE's gated residual adding a block's output to its 4 streams) are
// built as a broadcast, not a concat of the copies: after a linear, HNRD 2.41's compile crashed
// (an access violation in QnnGraph_finalize) on the concat's form at 128 rows, the broadcast's
// compiled and is right (TestStreamsInject, 2026-12-08). Every part of Qwen4-35B-A3B's prompt
// program but those before the attention crashed so.
var StreamsBroadcast = map[string]bool{"qwen4moe": true}

// PreciseActivations are the architectures whose sigmoids go through Tanh and whose exact GELUs
// take the tanh form (lowerer.sigmoid, gelu): the vision and audio encoders of LFM3's models,
// which the HTP's Sigmoid and Gelu took far past fp16's own error (on a clip's features
// LFM3-Audio's encoder 3.96 % off the CPU's fp32 where the CPU in fp16 is 0.73 %, and transcribed
// "room twelve" as "room 11"; with these 0.82 %; LFM3-VL's vision encoder 6.3 → 0.82 % on random
// inputs, 2026-12-05). A language model's programs keep the HTP's Sigmoid: their SiLUs are in
// every step, and the packages made with them stay.
// The image models' too: RTMDet's (its SiLUs' sigmoids: rtmdet-m 44.6 → 0.50 % off the CPU
// interpreter on random inputs, rtmdet-s 38.8 → 0.96, rtmdet-tiny 9.7 → 0.44, which found no
// person in a picture of one; a run of rtmdet-m 37 → 60 ms) and MoGe-2's ViT (its exact GELUs:
// moge-2-vits 3.7 → 0.61 %, 139 → 193 ms), 2026-12-06.
var PreciseActivations = map[string]bool{"lfm3-audio-encoder": true, "lfm3-vision": true, "rtmdet": true, "moge-vit": true}

// forcePrecise takes PreciseActivations for every program (a test's, whose parts name no
// architecture).
var forcePrecise bool

// archTitles are the titles (llm.Arch.Title) the descriptions of the programs without weights
// (attention, mass) begin with, by the architecture: those programs have no metadata.
var archTitles = map[string]string{"gptoss": "gpt-oss ", "gemma4": "Gemma 4 "}

// RulesKey is what the compile cache key of the program at path takes beside FormatVersion for
// its architecture's rules (RootDivide, ExpFloor, PreciseActivations) and the lowerings only some
// programs take (tiles5): "" for the others, whose keys stay as they were, and "rootdivide" for
// gpt-oss's as before ExpFloor was apart from it.
func RulesKey(path string) string {
	m, err := mlpackage.ReadModel(path)
	if err != nil {
		return ""
	}
	key := ""
	switch r := rulesOf(m); {
	case r.rootDivide:
		key = "rootdivide"
	case r.expFloor:
		key = "expfloor"
	}
	if r := rulesOf(m); r.precise {
		key += "+preciseact"
	}
	if r := rulesOf(m); r.streams {
		key += "+streams"
	}
	if v := m.GetDescription().GetMetadata().GetUserDefined()[MetaOptimization]; v != "" {
		key += "+opt" + v
	}
	if tiles5(m) {
		// its Tile of five axes lowered on four (the lowerer's tile4): the contexts compiled
		// before crashed at run time
		key += "+tile4"
	}
	return key
}

// tiles5 reports whether m's main function has a Tile of five axes the lowerer builds on four
// (its first axis 1 and not repeated: PlamoBiModel's values repeated for its query heads).
func tiles5(m *mlspec.Model) bool {
	fn := m.GetMlProgram().GetFunctions()["main"]
	if fn == nil {
		return false
	}
	for _, op := range fn.GetBlockSpecializations()[fn.GetOpset()].GetOperations() {
		if op.GetType() != "tile" || len(op.GetOutputs()) != 1 {
			continue
		}
		if sh := shapeOf(op.GetOutputs()[0].GetType()); len(sh) == 5 && sh[0] == 1 {
			return true
		}
	}
	return false
}

// rulesOf is the rules of the architecture of m, by its metadata or, for a program without
// weights, its description's title.
func rulesOf(m *mlspec.Model) rules {
	md := m.GetDescription().GetMetadata()
	arch := md.GetUserDefined()["com.github.shibukawa.bonsaiai.arch"]
	if arch == "" {
		for a, t := range archTitles {
			if strings.HasPrefix(md.GetShortDescription(), t) {
				arch = a
			}
		}
	}
	return rules{rootDivide: RootDivide[arch], expFloor: ExpFloor[arch], precise: PreciseActivations[arch] || forcePrecise, streams: StreamsBroadcast[arch]}
}
