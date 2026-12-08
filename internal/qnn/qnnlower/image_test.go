//go:build arm64

package qnnlower_test

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// TestImageOps lowers the operations of the image models' programs (conv, upsample_nearest_neighbor,
// layer_norm, gelu, silu, tile) in a small program and compares the HTP with the CPU interpreter.
func TestImageOps(t *testing.T) {
	b := backend(t)
	rng := rand.New(rand.NewPCG(1, 2))
	vals := func(n int, s float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * s
		}
		return v
	}
	const C, H, W = 8, 6, 10
	part := &milpart.Part{Name: "ops", Model: "test", Body: func(g *milpart.Graph) {
		x := g.Input("x", 1, C, H, W)
		h := g.Conv2D(x, "c1", vals(16*C*9, 0.2), vals(16, 0.1), 16, 3, 1)
		h = g.Op("silu", map[string]any{"x": h}, h.Shape...)
		h = g.Op("upsample_nearest_neighbor", map[string]any{"x": h, "scale_factor_height": g.B.ScalarI32(2),
			"scale_factor_width": g.B.ScalarI32(2)}, 1, 16, 2*H, 2*W)
		h = g.Conv2D(h, "c2", vals(C*16, 0.3), nil, C, 1, 1) // (1, C, 2H, 2W)
		r := g.Reshape(h, 1, C, 4*H*W)
		r = g.AbsScaledLayerNorm(r, 1e-6)
		r = g.Activation(r, "gelu")
		r = g.Op("tile", map[string]any{"x": g.Reshape(r, 1, C, 1, 4*H*W), "reps": g.B.Ints(1, 1, 2, 1)}, 1, C, 2, 4*H*W)
		g.Output(r)
	}}
	path := filepath.Join(t.TempDir(), "ops.mlpackage")
	if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
		t.Fatal(err)
	}
	m, err := qnnlower.OpenPackage(b, path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	in := map[string][]float32{"x": vals(C*H*W, 2)}
	got := runHTP(t, m, in)
	want := runCPU(t, path, in)
	e := relErr(got, want)
	t.Logf("ops %v, relative error %.3g", m.Program.Ops, e)
	if e > 5e-3 {
		t.Errorf("relative error %.3g", e)
	}
}

// TestProgramParts runs the programs BONSAIAI_TEST_QNN_PARTS (paths, comma separated: the parts
// of an image model's export, .mlpackage) on the HTP with random inputs (BONSAIAI_TEST_QNN_SCALE,
// 1; an input named *bias zeros), timed over BONSAIAI_TEST_QNN_RUNS (3), and compares each output
// with the CPU interpreter's unless BONSAIAI_TEST_QNN_NOCPU is set; BONSAIAI_TEST_QNN_PRECISE
// lowers them with PreciseActivations' rules.
func TestProgramParts(t *testing.T) {
	paths := os.Getenv("BONSAIAI_TEST_QNN_PARTS")
	if paths == "" {
		t.Skip("BONSAIAI_TEST_QNN_PARTS not set")
	}
	b := backend(t)
	scale := 1.0
	if s, err := strconv.ParseFloat(os.Getenv("BONSAIAI_TEST_QNN_SCALE"), 64); err == nil {
		scale = s
	}
	runs := 3
	if n, err := strconv.Atoi(os.Getenv("BONSAIAI_TEST_QNN_RUNS")); err == nil {
		runs = n
	}
	if os.Getenv("BONSAIAI_TEST_QNN_PRECISE") != "" {
		defer qnnlower.SetPrecise()()
	}
	for _, path := range strings.Split(paths, ",") {
		start := time.Now()
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Errorf("%s: %v", filepath.Base(path), err)
			continue
		}
		build := time.Since(start)
		rng := rand.New(rand.NewPCG(3, 4))
		in := map[string][]float32{}
		for name, sh := range m.Program.InShape {
			v := make([]float32, numel(sh))
			if !strings.HasSuffix(name, "bias") {
				for i := range v {
					v[i] = float32(rng.NormFloat64() * scale)
				}
			}
			in[name] = v
		}
		got := runHTPAll(t, m, in)
		start = time.Now()
		for range runs {
			if err := m.Run(); err != nil {
				t.Fatal(err)
			}
		}
		per := time.Since(start) / time.Duration(max(runs, 1))
		msg := ""
		if os.Getenv("BONSAIAI_TEST_QNN_NOCPU") == "" {
			want := runCPUAll(t, path, in)
			names := slices.Sorted(maps.Keys(got))
			for _, name := range names {
				e := relErr(got[name], want[name])
				if len(names) == 1 {
					msg += " relative error " + strconv.FormatFloat(e, 'g', 3, 64)
					continue
				}
				msg += fmt.Sprintf(" %s %.3g", name, e)
			}
			if len(names) > 1 {
				msg = " relative errors" + msg
			}
		}
		if os.Getenv("BONSAIAI_TEST_QNN_RELOAD") != "" { // the binary read back, as from the compile cache
			bin, err := m.Binary()
			if err != nil {
				t.Fatal(err)
			}
			meta := m.Meta()
			m.Close()
			t0 := time.Now()
			r, err := qnnlower.LoadBinary(b, bin, meta)
			if err != nil {
				t.Fatal(err)
			}
			msg += fmt.Sprintf(" binary %d MB read back in %v,", len(bin)>>20, time.Since(t0).Round(time.Millisecond))
			m = r
		}
		t.Logf("%s: build %v (finalize %v), a run %v,%s ops %v", filepath.Base(path), build.Round(time.Millisecond),
			m.Finalize.Round(time.Millisecond), per.Round(10*time.Microsecond), msg, m.Program.Ops)
		m.Close()
	}
}

func numel(sh []int) int {
	n := 1
	for _, d := range sh {
		n *= d
	}
	return n
}

// runHTP fills m's inputs from in and returns its one output y as float32.
func runHTP(t *testing.T, m *qnnlower.Model, in map[string][]float32) []float32 {
	t.Helper()
	for name, buf := range m.In() {
		v, ok := in[name]
		if !ok {
			t.Fatalf("no input %s", name)
		}
		bonsaiai.EncodeF16(buf, v)
	}
	if err := m.Run(); err != nil {
		t.Fatal(err)
	}
	if len(m.Out()) != 1 {
		t.Fatalf("%d outputs", len(m.Out()))
	}
	for _, buf := range m.Out() {
		out := make([]float32, len(buf)/2)
		bonsaiai.DecodeF16(out, buf)
		for _, v := range out {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Errorf("the HTP's output has %v", v)
				break
			}
		}
		return out
	}
	return nil
}

// runHTPAll fills m's inputs from in and returns every output as float32, by name.
func runHTPAll(t *testing.T, m *qnnlower.Model, in map[string][]float32) map[string][]float32 {
	t.Helper()
	for name, buf := range m.In() {
		v, ok := in[name]
		if !ok {
			t.Fatalf("no input %s", name)
		}
		bonsaiai.EncodeF16(buf, v)
	}
	if err := m.Run(); err != nil {
		t.Fatal(err)
	}
	outs := map[string][]float32{}
	for name, buf := range m.Out() {
		out := make([]float32, len(buf)/2)
		bonsaiai.DecodeF16(out, buf)
		for _, v := range out {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Errorf("the HTP's output %s has %v", name, v)
				break
			}
		}
		outs[name] = out
	}
	return outs
}

// runCPUAll runs the program at path on the CPU interpreter and returns every output, by name.
func runCPUAll(t *testing.T, path string, in map[string][]float32) map[string][]float32 {
	t.Helper()
	p, c, err := milcpu.OpenPackage(path)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ins := map[string]milcpu.Tensor{}
	for name, sh := range p.Inputs() {
		ins[name] = milcpu.Tensor{Shape: sh, Data: in[name]}
	}
	outs, err := p.Run(ins, milcpu.Options{})
	if err != nil {
		t.Fatal(err)
	}
	got := map[string][]float32{}
	for name, o := range outs {
		got[name] = o.Data
	}
	return got
}

func runCPU(t *testing.T, path string, in map[string][]float32) []float32 {
	t.Helper()
	p, err := runner.Open(context.Background(), nil, path)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	y, err := p.Run(context.Background(), in)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

// TestGeluSpeed times a linear of BONSAIAI_TEST_QNN_GELU rows (4096) from 2048 to 8192 and a GELU
// in each form qnnlower may build, on the HTP, and their error against the CPU interpreter.
func TestGeluSpeed(t *testing.T) {
	b := backend(t)
	rows := 4096
	if n, err := strconv.Atoi(os.Getenv("BONSAIAI_TEST_QNN_GELU")); err == nil {
		rows = n
	}
	rng := rand.New(rand.NewPCG(9, 9))
	w := make([]float32, 2048*8192)
	for i := range w {
		w[i] = float32(rng.NormFloat64() / math.Sqrt(2048))
	}
	x := make([]float32, rows*2048)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	forms := []string{"none", "exact", "tanh"}
	if v := os.Getenv("BONSAIAI_TEST_QNN_GELU_FORMS"); v != "" {
		forms = strings.Split(v, ",")
	}
	for _, form := range forms {
		part := &milpart.Part{Name: "gelu", Model: "test", Body: func(g *milpart.Graph) {
			h := g.LinearConst(g.Input("x", 1, rows, 2048), "w", w, 8192, nil)
			switch form {
			case "exact":
				h = g.Activation(h, "gelu")
			case "tanh":
				h = g.Activation(h, "gelu_new")
			}
			g.Output(h)
		}}
		path := filepath.Join(t.TempDir(), form+".mlpackage")
		if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
			t.Fatal(err)
		}
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Errorf("%s: %v", form, err)
			continue
		}
		got := runHTP(t, m, map[string][]float32{"x": x})
		start := time.Now()
		for range 5 {
			if err := m.Run(); err != nil {
				t.Fatal(err)
			}
		}
		per := time.Since(start) / 5
		msg := ""
		if form != "none" {
			ref := make([]float32, len(got))
			// the exact GELU of the linear's output on the HTP, in float64
			mn := &milpart.Part{Name: "lin", Model: "test", Body: func(g *milpart.Graph) {
				g.Output(g.LinearConst(g.Input("x", 1, rows, 2048), "w", w, 8192, nil))
			}}
			p2 := filepath.Join(t.TempDir(), "lin.mlpackage")
			if _, err := llm.WritePart(p2, mn, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
				t.Fatal(err)
			}
			m2, err := qnnlower.OpenPackage(b, p2)
			if err != nil {
				t.Fatal(err)
			}
			h := runHTP(t, m2, map[string][]float32{"x": x})
			m2.Close()
			for i, v := range h {
				ref[i] = float32(0.5 * float64(v) * (1 + math.Erf(float64(v)/math.Sqrt2)))
			}
			msg = " relative error " + strconv.FormatFloat(relErr(got, ref), 'g', 3, 64)
		}
		t.Logf("%-5s %v a run,%s ops %v", form, per.Round(10*time.Microsecond), msg, m.Program.Ops)
		m.Close()
	}
}

// TestImageAttention times the self-attention of Anima's DiT at 1024 x 1024 (16 heads of 128 over
// 4096 patches; the queries BONSAIAI_TEST_QNN_QCHUNK at a time, 512) on the HTP, in the forms
// BONSAIAI_TEST_QNN_ATTN_FORMS (chunks, keyfirst).
func TestImageAttention(t *testing.T) {
	b := backend(t)
	const H, N, D = 16, 4096, 128
	qc := 512
	if n, err := strconv.Atoi(os.Getenv("BONSAIAI_TEST_QNN_QCHUNK")); err == nil {
		qc = n
	}
	forms := []string{"chunks"}
	if v := os.Getenv("BONSAIAI_TEST_QNN_ATTN_FORMS"); v != "" {
		forms = strings.Split(v, ",")
	}
	rng := rand.New(rand.NewPCG(1, 1))
	in := map[string][]float32{}
	for _, n := range []string{"q", "k", "v"} {
		x := make([]float32, H*N*D)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.3)
		}
		in[n] = x
	}
	for _, form := range forms {
		part := &milpart.Part{Name: "attn", Model: "test", Body: func(g *milpart.Graph) {
			q, k, v := g.Input("q", 1, H, N, D), g.Input("k", 1, H, N, D), g.Input("v", 1, H, N, D)
			switch form {
			case "chunks":
				g.Output(g.QChunkAttention(q, k, v, 1, nil, qc))
			case "chunks-mask": // the keys past the patches of a smaller picture masked (an input)
				g.Output(g.QChunkAttention(q, k, v, 1, g.Input("mask", 1, 1, 1, N), qc))
			case "scores": // the scores and the softmax alone
				s := g.MatMul(g.Slice(q, 2, 0, qc), k, false, true)
				g.Output(g.Op("softmax", map[string]any{"x": s, "axis": g.B.ScalarI32(-1)}, s.Shape...))
			case "qk": // the scores alone
				g.Output(g.MatMul(g.Slice(q, 2, 0, qc), k, false, true))
			}
		}}
		path := filepath.Join(t.TempDir(), form+".mlpackage")
		if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
			t.Fatal(err)
		}
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Errorf("%s: %v", form, err)
			continue
		}
		if _, ok := m.Program.InShape["mask"]; ok {
			mk := make([]float32, N)
			for i := 3995; i < N; i++ {
				mk[i] = -1e4
			}
			in["mask"] = mk
		}
		runHTP(t, m, in)
		start := time.Now()
		for range 5 {
			if err := m.Run(); err != nil {
				t.Fatal(err)
			}
		}
		per := time.Since(start) / 5
		t.Logf("%-8s qchunk %d: %v a run, ops %v", form, qc, per.Round(10*time.Microsecond), m.Program.Ops)
		m.Close()
	}
}

// TestImageHeads times what Anima's DiT does to a projection's heads before the attention (1024 x
// 1024: (1, 4096, 2048) as 16 heads of 128): the norm, the rotation and the transpose, in the
// parts BONSAIAI_TEST_QNN_HEAD_FORMS (all, norm, rope, transpose).
func TestImageHeads(t *testing.T) {
	b := backend(t)
	const R, H, D = 4096, 16, 128
	forms := []string{"all", "norm", "rope", "transpose", "copy"}
	if v := os.Getenv("BONSAIAI_TEST_QNN_HEAD_FORMS"); v != "" {
		forms = strings.Split(v, ",")
	}
	rng := rand.New(rand.NewPCG(2, 2))
	x := make([]float32, R*H*D)
	for i := range x {
		x[i] = float32(rng.NormFloat64() * 3)
	}
	w := make([]float32, D)
	cs, sn := make([]float32, R*D), make([]float32, R*D)
	for i := range w {
		w[i] = 1 + float32(rng.NormFloat64()*0.1)
	}
	for i := range cs {
		a := rng.Float64() * 6
		cs[i], sn[i] = float32(math.Cos(a)), float32(math.Sin(a))
	}
	for _, form := range forms {
		part := &milpart.Part{Name: "heads", Model: "test", Body: func(g *milpart.Graph) {
			y := g.Reshape(g.Input("x", 1, R, H*D), 1, R, H, D)
			cos, sin := g.F16s("cos", []int{1, R, 1, D}, cs), g.F16s("sin", []int{1, R, 1, D}, sn)
			norm := func(y *mlpackage.Var) *mlpackage.Var {
				return g.RMSNormWith(g.AbsScaled(y, -1), "w", slices.Clone(w), 1e-6, 1)
			}
			switch form {
			case "all":
				y = g.Transpose(g.ApplyRope(norm(y), cos, sin), 0, 2, 1, 3)
			case "norm":
				y = norm(y)
			case "rope":
				y = g.ApplyRope(y, cos, sin)
			case "transpose":
				y = g.Transpose(y, 0, 2, 1, 3)
			case "copy":
				y = g.Scale(y, 2)
			}
			g.Output(y)
		}}
		path := filepath.Join(t.TempDir(), form+".mlpackage")
		if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
			t.Fatal(err)
		}
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Errorf("%s: %v", form, err)
			continue
		}
		in := map[string][]float32{"x": x}
		got := runHTP(t, m, in)
		start := time.Now()
		for range 5 {
			if err := m.Run(); err != nil {
				t.Fatal(err)
			}
		}
		per := time.Since(start) / 5
		e := relErr(got, runCPU(t, path, in))
		t.Logf("%-9s %v a run, relative error %.3g, ops %v", form, per.Round(10*time.Microsecond), e, m.Program.Ops)
		m.Close()
	}
}

// TestLayerNormRange checks the HTP's LayerNorm over rows of large values without the division by
// their largest magnitude (milpart.AbsScaledLayerNorm) that keeps the Neural Engine's fp16 squares
// in range: Anima's residual stream reaches 2.7e5 / 32 (mil.DitScale). The reference is float64.
func TestLayerNormRange(t *testing.T) {
	b := backend(t)
	const R, C = 4096, 2048
	rng := rand.New(rand.NewPCG(4, 4))
	for _, s := range []float64{1, 300, 8500} {
		x := make([]float32, R*C)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * s / 10)
			if rng.IntN(500) == 0 {
				x[i] = float32(s * (rng.Float64()*2 - 1))
			}
		}
		for _, form := range []string{"plain", "scaled", "rms", "rms-scaled"} {
			part := &milpart.Part{Name: "ln", Model: "test", Body: func(g *milpart.Graph) {
				x := g.Input("x", 1, R, C)
				ones := make([]float32, C)
				for i := range ones {
					ones[i] = 1
				}
				switch form {
				case "scaled":
					g.Output(g.AbsScaledLayerNorm(x, 1e-6))
					return
				case "rms":
					g.Output(g.RMSNormWith(x, "w", ones, 1e-6, 1))
					return
				case "rms-scaled":
					g.Output(g.RMSNormWith(g.AbsScaled(x, -1), "w", ones, 1e-6, 1))
					return
				}
				zeros := make([]float32, C)
				g.Output(g.Op("layer_norm", map[string]any{"x": x, "axes": g.B.Ints(-1), "gamma": g.F16s("g", []int{C}, ones),
					"beta": g.F16s("b", []int{C}, zeros), "epsilon": g.B.ScalarF16(1e-6)}, x.Shape...))
			}}
			path := filepath.Join(t.TempDir(), form+".mlpackage")
			if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
				t.Fatal(err)
			}
			m, err := qnnlower.OpenPackage(b, path)
			if err != nil {
				t.Fatal(err)
			}
			// the input as the HTP reads it, in fp16
			xb := make([]byte, 2*len(x))
			bonsaiai.EncodeF16(xb, x)
			xh := make([]float32, len(x))
			bonsaiai.DecodeF16(xh, xb)
			got := runHTP(t, m, map[string][]float32{"x": x})
			start := time.Now()
			for range 5 {
				m.Run()
			}
			per := time.Since(start) / 5
			m.Close()
			want := make([]float32, len(x))
			for r := 0; r < R; r++ {
				row := xh[r*C : (r+1)*C]
				var mu, v float64
				for _, a := range row {
					mu += float64(a)
				}
				mu /= C
				if strings.HasPrefix(form, "rms") {
					mu = 0
				}
				for _, a := range row {
					v += (float64(a) - mu) * (float64(a) - mu)
				}
				v /= C
				for i, a := range row {
					want[r*C+i] = float32((float64(a) - mu) / math.Sqrt(v+1e-6))
				}
			}
			t.Logf("values to %6g, %-6s: %v a run, relative error %.3g", s, form, per.Round(10*time.Microsecond), relErr(got, want))
		}
	}
}

// TestLoadBinaryTime times reading back the compiled contexts BONSAIAI_TEST_QNN_BIN (NAME.qnn with
// NAME.qnn.json beside, comma separated) and freeing them.
func TestLoadBinaryTime(t *testing.T) {
	paths := os.Getenv("BONSAIAI_TEST_QNN_BIN")
	if paths == "" {
		t.Skip("BONSAIAI_TEST_QNN_BIN not set")
	}
	b := backend(t)
	for _, p := range strings.Split(paths, ",") {
		bin, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		raw, err := os.ReadFile(p + ".json")
		if err != nil {
			t.Fatal(err)
		}
		var meta qnnlower.Meta
		if err := json.Unmarshal(raw, &meta); err != nil {
			t.Fatal(err)
		}
		for range 2 {
			t0 := time.Now()
			m, err := qnnlower.LoadBinary(b, bin, meta)
			if err != nil {
				t.Fatal(err)
			}
			t1 := time.Now()
			m.Run()
			t2 := time.Now()
			m.Close()
			t.Logf("%s (%d MB): load %v, first run %v, close %v", filepath.Base(p), len(bin)>>20, t1.Sub(t0).Round(time.Millisecond), t2.Sub(t1).Round(time.Millisecond), time.Since(t2).Round(time.Millisecond))
		}
	}
}

// TestImageRulesLeaveOthers lowers the programs BONSAIAI_TEST_QNN_PARTS (comma separated: a
// language model's, as internal/chat converts them) with the image models' rules (RowsForm,
// NormUnscaled, CopyInputs, LinearConv) and without, and fails where they differ: a program they change
// needs qnnlower.FormatVersion raised (its compile cache and qnn-ARCH packages).
func TestImageRulesLeaveOthers(t *testing.T) {
	paths := os.Getenv("BONSAIAI_TEST_QNN_PARTS")
	if paths == "" {
		t.Skip("BONSAIAI_TEST_QNN_PARTS not set")
	}
	b := backend(t)
	set := func(on bool) {
		qnnlower.RowsForm, qnnlower.NormUnscaled, qnnlower.CopyInputs, qnnlower.LinearConv, qnnlower.HeadRules = on, on, on, on, on
		qnnlower.ScaledScores = on
	}
	defer set(true)
	for _, p := range strings.Split(paths, ",") {
		set(true)
		with, rules, err := qnnlower.LowerOps(b, p)
		if err != nil {
			t.Fatal(err)
		}
		set(false)
		without, _, err := qnnlower.LowerOps(b, p)
		if err != nil {
			t.Fatal(err)
		}
		if rules {
			t.Errorf("%s took an image model's rules: its compiled contexts would carry ImageRulesVersion", filepath.Base(p))
		}
		if fmt.Sprint(with) != fmt.Sprint(without) {
			t.Errorf("%s: %v with the rules, %v without", filepath.Base(p), with, without)
		} else {
			t.Logf("%s: the same", filepath.Base(p))
		}
	}
}

// TestLoadBinaryParallel reads back the contexts BONSAIAI_TEST_QNN_BIN all at once, each in a
// goroutine, against one after another.
func TestLoadBinaryParallel(t *testing.T) {
	paths := os.Getenv("BONSAIAI_TEST_QNN_BIN")
	if paths == "" {
		t.Skip("BONSAIAI_TEST_QNN_BIN not set")
	}
	b := backend(t)
	type ctxFile struct {
		bin  []byte
		meta qnnlower.Meta
	}
	var fs []ctxFile
	for _, p := range strings.Split(paths, ",") {
		bin, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := os.ReadFile(p + ".json")
		var meta qnnlower.Meta
		json.Unmarshal(raw, &meta)
		fs = append(fs, ctxFile{bin, meta})
	}
	for _, parallel := range []bool{false, true} {
		t0 := time.Now()
		ms := make([]*qnnlower.Model, len(fs))
		errs := make([]error, len(fs))
		done := make(chan int, len(fs))
		for i, f := range fs {
			load := func(i int, f ctxFile) {
				ms[i], errs[i] = qnnlower.LoadBinary(b, f.bin, f.meta)
				done <- i
			}
			if parallel {
				go load(i, f)
			} else {
				load(i, f)
			}
		}
		for range fs {
			<-done
		}
		el := time.Since(t0)
		for i, m := range ms {
			if errs[i] != nil {
				t.Fatal(errs[i])
			}
			m.Close()
		}
		t.Logf("parallel %v: %d contexts in %v", parallel, len(fs), el.Round(time.Millisecond))
	}
}

// TestModulation times a DiT block's modulated LayerNorm over (1, 4096, 2048) as qnnlower builds
// it, its scale and shift taken as the DiT takes them (slices of a linear of the time row),
// given as inputs, or constants.
func TestModulation(t *testing.T) {
	b := backend(t)
	const R, C = 4096, 2048
	rng := rand.New(rand.NewPCG(6, 6))
	vals := func(n int, s float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * s)
		}
		return v
	}
	w := vals(3*C*C/8, 0.02)
	for _, form := range []string{"linear", "inputs", "consts", "ln-only"} {
		part := &milpart.Part{Name: "mod", Model: "test", Body: func(g *milpart.Graph) {
			x := g.Input("x", 1, R, C)
			tr := g.Input("t", 1, 1, C/8)
			var shift, scale *mlpackage.Var
			switch form {
			case "linear":
				m := g.LinearConst(tr, "m", w, 3*C, nil)
				shift, scale = g.Slice(m, -1, 0, C), g.AddScalar(g.Slice(m, -1, C, 2*C), 1)
			case "inputs":
				shift, scale = g.Input("shift", 1, 1, C), g.Input("scale", 1, 1, C)
			case "consts":
				shift, scale = g.F16s("shift", []int{1, 1, C}, vals(C, 0.1)), g.F16s("scale", []int{1, 1, C}, vals(C, 0.1))
			}
			h := g.AbsScaledLayerNorm(x, 1e-6)
			if form != "ln-only" {
				h = g.Add(g.Mul(h, scale), shift)
			}
			g.Output(h)
		}}
		path := filepath.Join(t.TempDir(), form+".mlpackage")
		if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
			t.Fatal(err)
		}
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Fatal(err)
		}
		in := map[string][]float32{}
		for n, sh := range m.Program.InShape {
			in[n] = vals(numel(sh), 1)
		}
		runHTP(t, m, in)
		t0 := time.Now()
		for range 10 {
			m.Run()
		}
		t.Logf("%-8s %v a run, ops %v", form, (time.Since(t0) / 10).Round(10*time.Microsecond), m.Program.Ops)
		m.Close()
	}
}
