// Package calib measures the ranges of a model's activations on the CPU (internal/milcpu), for
// an NPU whose fast path takes integer activations of a fixed range: the Hexagon NPU's int8
// weights with 16 bit activations (internal/qnn/qnnlower). It runs when the programs are
// converted, so that the ranges are made once with them (and shared with them), the same on any
// machine.
package calib

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/milspec"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// File is the name of the ranges inside a program (.mlpackage) that internal/qnn/qnnlower reads.
const File = "qnn-ranges.json"

// Version is the version of the measurement: raise it when the texts or the way change.
const Version = 1

// Ranges are the largest magnitudes of the linears' inputs and outputs over the calibration
// texts, by the MIL name of the linear's weight, times a margin and rounded up (Round). InRMS is
// the input's root mean square (the largest of a call's), to tell a range of outliers.
type Ranges struct {
	Version int               `json:"version"`
	Margin  float64           `json:"margin"`
	Linears map[string]Linear `json:"linears"`
}

// Linear is one linear's ranges.
type Linear struct {
	In    float32 `json:"in"`
	Out   float32 `json:"out"`
	InRMS float32 `json:"in_rms"`
}

//go:embed texts
var texts embed.FS

// Texts are the calibration texts (English, Japanese and Go: the project's own README and code).
func Texts() []string {
	ents, _ := texts.ReadDir("texts")
	var out []string
	for _, e := range ents {
		b, _ := texts.ReadFile("texts/" + e.Name())
		out = append(out, string(b))
	}
	return out
}

// Measure reads the texts (token ids, Seqs) through the model converted with opts' weight
// formats as one program on the CPU, 64 tokens a call, and returns its linears' ranges times
// margin (for texts unlike the calibration's: model-recipes.yaml qualcomm.calibration).
func Measure(ctx context.Context, model llm.Model, w llm.Weights, opts llm.Options, seqs [][]int32, margin float64, log io.Writer) (*Ranges, error) {
	if margin < 1 {
		return nil, fmt.Errorf("calib: a margin of %v (1 or more)", margin)
	}
	cached, ok := model.(llm.Cached)
	if !ok {
		return nil, fmt.Errorf("calib: the model has no cache")
	}
	const q = 64
	longest := 0
	for _, s := range seqs {
		longest = max(longest, len(s))
	}
	o := opts
	o.Seq, o.Cache, o.Paged, o.LastRow, o.KVOnly, o.Hidden, o.HeadRows = q, (longest+q-1)/q*q+q, 0, false, false, false, nil
	o.Backend = ""
	dir, err := os.MkdirTemp("", "bonsaiai-calib")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "m.mlpackage")
	if _, err := llm.WritePart(path, model, w, o, nil); err != nil {
		return nil, err
	}
	prog, f, err := milcpu.OpenPackage(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	lins, err := linears(path)
	if err != nil {
		return nil, err
	}
	p, err := cpuProgram(path, prog)
	if err != nil {
		return nil, err
	}
	amax := map[string]float32{}
	rms := map[string]float32{}
	trace := func(_, name string, m, r float32) {
		amax[name] = max(amax[name], m)
		rms[name] = max(rms[name], r)
	}
	p.Program.Run = func() error { return p.Run(milcpu.Options{Trace: trace}) }
	start := time.Now()
	for _, ids := range seqs {
		s, err := decode.New(p.Program, cached)
		if err != nil {
			return nil, err
		}
		for i := 0; i < len(ids); i += q {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			var rows [][]float32
			for _, id := range ids[i:min(i+q, len(ids))] {
				r, err := llm.TokenRow(w, model, id)
				if err != nil {
					return nil, err
				}
				rows = append(rows, r)
			}
			if _, err := s.Step(rows); err != nil {
				return nil, err
			}
		}
	}
	r := &Ranges{Version: Version, Margin: margin, Linears: map[string]Linear{}}
	for _, l := range lins {
		in, ok1 := amax[l.x]
		out, ok2 := amax[l.y]
		if !ok1 || !ok2 {
			continue // an input of the program: not traced
		}
		if in == 0 || out == 0 || isBad(in) || isBad(out) {
			return nil, fmt.Errorf("calib: %s: ranges %v and %v", l.weight, in, out)
		}
		m := float32(margin)
		r.Linears[l.weight] = Linear{In: Round(in * m), Out: Round(out * m), InRMS: Round(rms[l.x])}
	}
	if log != nil {
		fmt.Fprintf(log, "calibrated %d of %d linears' ranges on the CPU over %d texts in %v\n", len(r.Linears), len(lins), len(seqs), time.Since(start).Round(time.Second))
	}
	return r, nil
}

func isBad(v float32) bool { return math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) }

// Round rounds v up to m · 2^e with m one of 1, 1.25, 1.5 or 1.75: the CPU's sums in another
// order (another machine's threads) then give the same ranges.
func Round(v float32) float32 {
	if v <= 0 {
		return 0
	}
	e := math.Floor(math.Log2(float64(v)))
	m := float64(v) / math.Exp2(e)
	m = math.Ceil(m*4) / 4
	return float32(m * math.Exp2(e))
}

type linear struct{ x, y, weight string }

// linears lists the program's linears: the names of their input, output and weight (through
// identities).
func linears(path string) ([]linear, error) {
	m, err := mlpackage.ReadModel(path)
	if err != nil {
		return nil, err
	}
	fn := m.GetMlProgram().GetFunctions()["main"]
	block := fn.GetBlockSpecializations()[fn.GetOpset()]
	alias := map[string]string{}
	for _, op := range block.GetOperations() {
		if op.GetType() == "identity" {
			if n := op.GetInputs()["x"].GetArguments()[0].GetName(); n != "" {
				alias[op.GetOutputs()[0].GetName()] = n
			}
		}
	}
	resolve := func(n string) string {
		for {
			a, ok := alias[n]
			if !ok {
				return n
			}
			n = a
		}
	}
	var out []linear
	for _, op := range block.GetOperations() {
		if op.GetType() != "linear" {
			continue
		}
		x, wt := arg(op, "x"), arg(op, "weight")
		if x == "" || wt == "" {
			continue
		}
		out = append(out, linear{x: resolve(x), y: op.GetOutputs()[0].GetName(), weight: resolve(wt)})
	}
	return out, nil
}

func arg(op *milspec.Operation, key string) string {
	a := op.GetInputs()[key]
	if a == nil || len(a.GetArguments()) != 1 {
		return ""
	}
	return a.GetArguments()[0].GetName()
}

type program struct {
	decode.Program
	Run func(milcpu.Options) error
}

// cpuProgram is the CPU interpreter's prog as a decode.Program (fp16 bytes in and out).
func cpuProgram(path string, prog *milcpu.Program) (*program, error) {
	return cpuProgramOf(path, prog.Inputs(), func() (*milcpu.Program, func(), error) { return prog, func() {}, nil })
}

// cpuProgramReopened is cpuProgram of the program at path opened for each run and closed after
// it: the interpreter keeps a program's weights as float32 once it has run, which for every part
// of a large model at once is more than the machine has (Qwen4-35B-A3B's 2.4 billion weights
// outside its experts: 21 GB of the process with Go's collector, on 32 GB beside the experts).
func cpuProgramReopened(path string) (*program, error) {
	prog, f, err := milcpu.OpenPackage(path)
	if err != nil {
		return nil, err
	}
	shapes := prog.Inputs()
	f.Close()
	return cpuProgramOf(path, shapes, func() (*milcpu.Program, func(), error) {
		prog, f, err := milcpu.OpenPackage(path)
		if err != nil {
			return nil, nil, err
		}
		return prog, func() { f.Close() }, nil
	})
}

// cpuProgramOf is cpuProgram of the program open gives for a run, of inputs shapes, and what
// releases it after the run.
func cpuProgramOf(path string, shapes map[string][]int, open func() (*milcpu.Program, func(), error)) (*program, error) {
	m, err := mlpackage.ReadModel(path)
	if err != nil {
		return nil, err
	}
	p := &program{Program: decode.Program{In: map[string][]byte{}, Out: map[string][]byte{}, InShape: shapes, OutShape: map[string][]int{}}}
	for name, sh := range p.InShape {
		p.In[name] = make([]byte, 2*numel(sh))
	}
	for _, o := range m.GetDescription().GetOutput() {
		var sh []int
		for _, d := range o.GetType().GetMultiArrayType().GetShape() {
			sh = append(sh, int(d))
		}
		p.OutShape[o.GetName()] = sh
		p.Out[o.GetName()] = make([]byte, 2*numel(sh))
	}
	p.Run = func(opts milcpu.Options) error {
		in := map[string]milcpu.Tensor{}
		for name, sh := range p.InShape {
			v := make([]float32, numel(sh))
			b := p.In[name]
			for i := range v {
				v[i] = vecops.F16Value(uint16(b[2*i]) | uint16(b[2*i+1])<<8)
			}
			in[name] = milcpu.Tensor{Shape: sh, Data: v}
		}
		prog, done, err := open()
		if err != nil {
			return err
		}
		res, err := prog.Run(in, opts)
		done()
		for name, o := range res {
			b := p.Out[name]
			for i, x := range o.Data {
				h := vecops.F16Bits(x)
				b[2*i], b[2*i+1] = byte(h), byte(h>>8)
			}
		}
		return err
	}
	p.Program.Run = func() error { return p.Run(milcpu.Options{}) }
	return p, nil
}

func numel(sh []int) int {
	n := 1
	for _, d := range sh {
		n *= d
	}
	return n
}

// Write writes r as File inside each program (.mlpackage) of paths, with the linears of the
// others too (a few kilobytes).
func Write(r *Ranges, paths ...string) error {
	b, err := json.MarshalIndent(r, "", "\t")
	if err != nil {
		return err
	}
	for _, p := range paths {
		if err := os.WriteFile(filepath.Join(p, File), b, 0o644); err != nil {
			return err
		}
	}
	return nil
}

// Read reads the ranges inside the program at path; nil when it has none.
func Read(path string) (*Ranges, error) {
	b, err := os.ReadFile(filepath.Join(path, File))
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var r Ranges
	if err := json.Unmarshal(b, &r); err != nil {
		return nil, fmt.Errorf("calib: %s: %w", path, err)
	}
	return &r, nil
}

// Names lists r's weights, sorted (for logs).
func (r *Ranges) Names() []string {
	var out []string
	for k := range r.Linears {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// Encoder is a tokenizer.
type Encoder interface{ Encode(string) []int32 }

// Seqs are the calibration texts' tokens, tokens of each at most.
func Seqs(tok Encoder, tokens int) ([][]int32, error) {
	if tokens < 1 {
		return nil, fmt.Errorf("calib: %d tokens of each text", tokens)
	}
	var out [][]int32
	for _, s := range Texts() {
		ids := tok.Encode(s)
		if len(ids) == 0 {
			return nil, fmt.Errorf("calib: a text without tokens")
		}
		out = append(out, ids[:min(tokens, len(ids))])
	}
	return out, nil
}
