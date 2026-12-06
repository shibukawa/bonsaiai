//go:build arm64

package qnnlower_test

import (
	"cmp"
	"encoding/binary"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen3"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// The program without a cache of the first BONSAIAI_TEST_QWEN3_LAYERS (2) layers of a real Qwen3
// over a few tokens, every intermediate value on the HTP against the CPU interpreter rounding to
// fp16: the first values that differ, to find what the HTP computes otherwise.
func TestQwen3Intermediates(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_QWEN3_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_QWEN3_DIR not set")
	}
	b := backend(t)
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := qwen3.ParseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors"), qwen3.Arch)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tokens := []int32{151644, 872, 198, 3838} // <|im_start|>user\nWhat
	layers := 2
	path, err := llm.Convert(qwen3.Arch, cfg, w, filepath.Join(t.TempDir(), "m.mlpackage"), "none", 0,
		llm.Options{Seq: len(tokens), Format: "fp16", Layers: layers}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	emb, err := llm.Embed(w, cfg, tokens)
	if err != nil {
		t.Fatal(err)
	}
	// the CPU's values, in program order
	prog, f, err := milcpu.OpenPackage(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var order []string
	cpu := map[string][]float32{}
	maxAbs := map[string]float32{}
	if _, err := prog.Run(map[string]milcpu.Tensor{"x": {Data: emb}}, milcpu.Options{RoundF16: true,
		Value: func(name string, data []float32) {
			order = append(order, name)
			cpu[name] = append([]float32(nil), data...)
		},
		Trace: func(typ, name string, m, rms float32) { maxAbs[name] = m },
	}); err != nil {
		t.Fatal(err)
	}
	mdl, err := mlpackage.ReadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, in := range mdl.GetDescription().GetInput() {
		t.Logf("input %s %v", in.GetName(), in.GetType().GetMultiArrayType().GetShape())
	}
	m, err := qnnlower.OpenPackage(b, path, order...)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	x := m.In()["x"]
	for i, v := range emb {
		binary.LittleEndian.PutUint16(x[2*i:], vecops.F16Bits(v))
	}
	if err := m.Run(); err != nil {
		t.Fatal(err)
	}
	threshold := 2e-2
	if v, err := strconv.ParseFloat(os.Getenv("BONSAIAI_TEST_QNN_THRESHOLD"), 64); err == nil {
		threshold = v
	}
	shown := 0
	for _, name := range order {
		buf, ok := m.Out()[name]
		if !ok {
			continue
		}
		got := make([]float32, len(buf)/2)
		for i := range got {
			got[i] = vecops.F16Value(binary.LittleEndian.Uint16(buf[2*i:]))
		}
		want := cpu[name]
		if len(want) != len(got) {
			continue
		}
		e := relErr(got, want)
		var gmax float32
		nan := 0
		for _, v := range got {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				nan++
			}
			gmax = max(gmax, float32(math.Abs(float64(v))))
		}
		if e > threshold || nan > 0 {
			t.Logf("%-50s rel %.3g  max|cpu| %.4g  max|htp| %.4g  nan/inf %d", name, e, maxAbs[name], gmax, nan)
			if shown++; shown >= 25 {
				break
			}
		}
	}
	t.Logf("%d values compared, %d off", len(m.Out()), shown)
}

// TestProgramIntermediates runs the program BONSAIAI_TEST_QNN_PROGRAM on random inputs (normal,
// times BONSAIAI_TEST_QNN_SCALE, 1) with every intermediate value an output, on the HTP and on the
// CPU interpreter rounding to fp16, and lists the first that differ past BONSAIAI_TEST_QNN_THRESHOLD
// (2e-2) or hold NaN or Inf: where an image model's program goes wrong on the HTP.
func TestProgramIntermediates(t *testing.T) {
	path := os.Getenv("BONSAIAI_TEST_QNN_PROGRAM")
	if path == "" {
		t.Skip("BONSAIAI_TEST_QNN_PROGRAM not set")
	}
	b := backend(t)
	scale := 1.0
	if s, err := strconv.ParseFloat(os.Getenv("BONSAIAI_TEST_QNN_SCALE"), 64); err == nil {
		scale = s
	}
	prog, f, err := milcpu.OpenPackage(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rng := rand.New(rand.NewPCG(3, 4))
	in := map[string]milcpu.Tensor{}
	for name, sh := range prog.Inputs() {
		n := 1
		for _, d := range sh {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = vecops.F16Value(vecops.F16Bits(float32(rng.NormFloat64() * scale)))
		}
		in[name] = milcpu.Tensor{Shape: sh, Data: v}
	}
	var order []string
	cpu := map[string][]float32{}
	maxAbs := map[string]float32{}
	types := map[string]string{}
	if _, err := prog.Run(in, milcpu.Options{RoundF16: true,
		Value: func(name string, data []float32) {
			order = append(order, name)
			cpu[name] = append([]float32(nil), data...)
		},
		Trace: func(typ, name string, m, rms float32) { maxAbs[name], types[name] = m, typ },
	}); err != nil {
		t.Fatal(err)
	}
	m, err := qnnlower.OpenPackage(b, path, order...)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for name, buf := range m.In() {
		vecops.F32ToF16(buf, in[name].Data)
	}
	if err := m.Run(); err != nil {
		t.Fatal(err)
	}
	threshold := 2e-2
	if v, err := strconv.ParseFloat(os.Getenv("BONSAIAI_TEST_QNN_THRESHOLD"), 64); err == nil {
		threshold = v
	}
	shown := 0
	for _, name := range order {
		buf, ok := m.Out()[name]
		if !ok {
			continue
		}
		got := make([]float32, len(buf)/2)
		vecops.F16ToF32(got, buf)
		want := cpu[name]
		if len(want) != len(got) {
			continue
		}
		e := relErr(got, want)
		var gmax float32
		nan := 0
		for _, v := range got {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				nan++
			}
			gmax = max(gmax, float32(math.Abs(float64(v))))
		}
		if e > threshold || nan > 0 {
			t.Logf("%-12s %-50s rel %.3g  max|cpu| %.4g  max|htp| %.4g  nan/inf %d", types[name], name, e, maxAbs[name], gmax, nan)
			if shown++; shown >= 25 {
				break
			}
		}
	}
	t.Logf("%d values compared, %d off", len(m.Out()), shown)
}

// TestProgramCuts runs the program BONSAIAI_TEST_QNN_PROGRAM cut after every BONSAIAI_TEST_QNN_STEP
// (10) of its operations (qnnlower.CutOps, from BONSAIAI_TEST_QNN_FROM to BONSAIAI_TEST_QNN_TO)
// on random inputs as TestProgramIntermediates does, and compares each cut's last value with the
// CPU interpreter's: where the HTP goes wrong when its graph fuses the operations around (every
// value an output, as TestProgramIntermediates makes them, fuses nothing).
func TestProgramCuts(t *testing.T) {
	path := os.Getenv("BONSAIAI_TEST_QNN_PROGRAM")
	if path == "" {
		t.Skip("BONSAIAI_TEST_QNN_PROGRAM not set")
	}
	b := backend(t)
	scale := 1.0
	if s, err := strconv.ParseFloat(os.Getenv("BONSAIAI_TEST_QNN_SCALE"), 64); err == nil {
		scale = s
	}
	step, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_STEP"), "10"))
	from, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_FROM"), "0"))
	to, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_TO"), "100000"))
	prog, f, err := milcpu.OpenPackage(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rng := rand.New(rand.NewPCG(3, 4))
	in := map[string]milcpu.Tensor{}
	for name, sh := range prog.Inputs() {
		n := 1
		for _, d := range sh {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = vecops.F16Value(vecops.F16Bits(float32(rng.NormFloat64() * scale)))
		}
		in[name] = milcpu.Tensor{Shape: sh, Data: v}
	}
	cpu := map[string][]float32{}
	if _, err := prog.Run(in, milcpu.Options{RoundF16: true, Value: func(name string, data []float32) {
		cpu[name] = append([]float32(nil), data...)
	}}); err != nil {
		t.Fatal(err)
	}
	defer func() { qnnlower.CutOps = 0 }()
	for n := max(step, from); n <= to; n += step {
		qnnlower.CutOps = n
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Fatal(err)
		}
		cut := m.Program.Cut
		for name, buf := range m.In() {
			vecops.F32ToF16(buf, in[name].Data)
		}
		if err := m.Run(); err != nil {
			t.Fatal(err)
		}
		buf, ok := m.Out()["cut__out"]
		if !ok {
			m.Close()
			break
		}
		got := make([]float32, len(buf)/2)
		vecops.F16ToF32(got, buf)
		_, name, _ := strings.Cut(cut, " ")
		t.Logf("up to %4d ops, ending at %-40s rel %.3g", n, cut, relErr(got, cpu[name]))
		m.Close()
	}
}
