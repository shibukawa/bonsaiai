//go:build arm64

package qnn

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// TestLayout checks the Go structs against the sizes and offsets of the QAIRT 2.52 headers
// (worked out by hand from include/QNN/QnnTypes.h for LP64: there is no C compiler on the
// Snapdragon machine; a run on the NPU also rejects a wrong layout).
func TestLayout(t *testing.T) {
	var tn Tensor
	var op OpConfig
	var p Param
	checks := []struct {
		name      string
		got, want uintptr
	}{
		{"sizeof(Qnn_QuantizeParams_t)", unsafe.Sizeof(QuantizeParams{}), 40},
		{"sizeof(Qnn_TensorV2_t)", unsafe.Sizeof(TensorV2{}), 136},
		{"sizeof(Qnn_Tensor_t)", unsafe.Sizeof(tn), 144},
		{"Qnn_TensorV2_t.quantizeParams", unsafe.Offsetof(tn.V2.Quant), 32},
		{"Qnn_TensorV2_t.rank", unsafe.Offsetof(tn.V2.Rank), 72},
		{"Qnn_TensorV2_t.dimensions", unsafe.Offsetof(tn.V2.Dimensions), 80},
		{"Qnn_TensorV2_t.memType", unsafe.Offsetof(tn.V2.MemType), 88},
		{"Qnn_TensorV2_t.clientBuf", unsafe.Offsetof(tn.V2.Data), 96},
		{"Qnn_TensorV2_t.isDynamicDimensions", unsafe.Offsetof(tn.V2.IsDynamicDimensions), 112},
		{"Qnn_TensorV2_t.sparseParams", unsafe.Offsetof(tn.V2.SparseType), 120},
		{"Qnn_TensorV2_t.isProduced", unsafe.Offsetof(tn.V2.IsProduced), 132},
		{"sizeof(Qnn_Param_t)", unsafe.Sizeof(p), 160},
		{"sizeof(Qnn_OpConfig_t)", unsafe.Sizeof(op), 80},
		{"Qnn_OpConfigV1_t.outputTensors", unsafe.Offsetof(op.Outputs), 72},
		{"sizeof(QnnGraph_Config_t)", unsafe.Sizeof(GraphConfig{}), 16},
		{"sizeof(QnnHtpGraph_CustomConfig_t)", unsafe.Sizeof(HTPGraphConfig{}), 56},
		{"QnnInterface_t function table", unsafe.Sizeof(interfaceHeader{}), 40},
	}
	for _, c := range checks {
		if c.got != c.want {
			t.Errorf("%s = %d, want %d", c.name, c.got, c.want)
		}
	}
}

// npu loads $BONSAIAI_QNN_LIB, copied alone into a temporary folder so that QnnHtp.dll finds no
// Stub beside it and takes the Hexagon NPU Runtime Driver path, and creates the HTP backend.
func npu(t *testing.T) *Backend {
	t.Helper()
	if os.Getenv("BONSAIAI_TEST_NPU") == "" {
		t.Skip("BONSAIAI_TEST_NPU not set")
	}
	src := os.Getenv(LibEnv)
	if src == "" {
		t.Skipf("%s not set", LibEnv)
	}
	dst := src
	if os.Getenv("BONSAIAI_TEST_QNN_TRADITIONAL") == "" {
		// Not t.TempDir: the loaded DLL cannot be deleted while the test binary runs.
		dir, err := os.MkdirTemp("", "bonsaiai-qnn-")
		if err != nil {
			t.Fatal(err)
		}
		dst = filepath.Join(dir, filepath.Base(src))
		copyFile(t, src, dst)
	}
	api, err := Load(dst)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("provider %q, core API %v, backend API %v, build %q", api.ProviderName, api.Version.Core, api.Version.Backend, api.BuildID())
	var level uint32
	if os.Getenv("BONSAIAI_TEST_QNN_LOG") != "" {
		level = LogVerbose // to the backend's default stream
	}
	b, err := api.NewBackend(level)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("devices %+v, user driver %q", b.Info, b.UserDriver())
	t.Cleanup(func() { b.Close() })
	return b
}

func copyFile(t *testing.T, src, dst string) {
	t.Helper()
	in, err := os.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.Copy(out, in); err != nil {
		t.Fatal(err)
	}
	if err := out.Close(); err != nil {
		t.Fatal(err)
	}
}

func f16(v []float32) []byte {
	b := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(b[2*i:], vecops.F16Bits(x))
	}
	return b
}

func fromF16(b []byte) []float32 {
	v := make([]float32, len(b)/2)
	for i := range v {
		v[i] = vecops.F16Value(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return v
}

func fp16Config() HTPGraphConfig {
	c := HTPGraphConfig{Option: HTPGraphPrecision}
	c.U[0] = PrecisionFloat16
	return c
}

// TestMatMulHNRD builds x[1,K] · W[K,N] in fp16 on the HTP, checks it against the CPU, checks the
// backend took the driver's path, saves the context binary, and runs the graph again from it.
func TestMatMulHNRD(t *testing.T) {
	b := npu(t)
	const K, N = 256, 128
	rng := rand.New(rand.NewPCG(1, 2))
	x := make([]float32, K)
	w := make([]float32, K*N)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	for i := range w {
		w[i] = float32(rng.NormFloat64()) / 16
	}
	// Round to fp16 first so the reference sees the values the NPU sees.
	x, w = fromF16(f16(x)), fromF16(f16(w))
	want := make([]float32, N)
	for n := 0; n < N; n++ {
		var s float64
		for k := 0; k < K; k++ {
			s += float64(x[k]) * float64(w[k*N+n])
		}
		want[n] = float32(s)
	}

	ctx, err := b.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	g, err := ctx.NewGraph("matmul", fp16Config())
	if err != nil {
		t.Fatal(err)
	}
	in, err := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: []uint32{1, K}})
	if err != nil {
		t.Fatal(err)
	}
	wt, err := g.Tensor(TensorSpec{Name: "w", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{K, N}, Data: f16(w)})
	if err != nil {
		t.Fatal(err)
	}
	out, err := g.Tensor(TensorSpec{Name: "y", Type: TensorAppRead, DataType: DataTypeFloat16, Dims: []uint32{1, N}})
	if err != nil {
		t.Fatal(err)
	}
	if err := g.Node("mm", "MatMul", nil, []*Tensor{in, wt}, []*Tensor{out}); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	if err := g.Finalize(); err != nil {
		t.Fatal(err)
	}
	t.Logf("finalize %v", time.Since(start))

	run := func(g *Graph) []float32 {
		t.Helper()
		xb := f16(x)
		yb := make([]byte, 2*N)
		ins := []Tensor{*in}
		ins[0].SetBuffer(xb)
		outs := []Tensor{*out}
		outs[0].SetBuffer(yb)
		if err := g.Execute(ins, outs); err != nil {
			t.Fatal(err)
		}
		return fromF16(yb)
	}
	compare := func(label string, got []float32) {
		t.Helper()
		var maxErr float64
		for i := range want {
			maxErr = math.Max(maxErr, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: max |err| %.4g (y[0] %v, want %v)", label, maxErr, got[0], want[0])
		if maxErr > 0.05 {
			t.Errorf("%s: max |err| %.4g", label, maxErr)
		}
	}
	compare("built", run(g))

	if os.Getenv("BONSAIAI_TEST_QNN_TRADITIONAL") == "" && b.UserDriver() == "" {
		t.Errorf("HtpUsrDrv.dll is not loaded: the backend did not take the Hexagon NPU Runtime Driver path")
	}

	bin, err := ctx.Binary()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("context binary %d bytes, head % x", len(bin), bin[:min(64, len(bin))])
	if sysLib := filepath.Join(filepath.Dir(os.Getenv(LibEnv)), "QnnSystem.dll"); fileExists(sysLib) {
		sys, err := LoadSystem(sysLib)
		if err != nil {
			t.Fatal(err)
		}
		info, err := sys.BinaryInfo(bin)
		if err != nil {
			t.Errorf("QnnSystem: %v", err)
		} else {
			t.Logf("QnnSystem %v: binary info v%d, backend %d, build %q, core %v, backend API %v, soc %q (model %d), context blob v%v %d bytes", sys.Version, info.Version, info.BackendID, info.BuildID, info.CoreAPI, info.Backend, info.SocVersion, info.SocModel, info.ContextBlobVersion, info.ContextBlobSize)
			for _, g := range info.Graphs {
				t.Logf("graph %q inputs %+v outputs %+v", g.Name, g.Inputs, g.Outputs)
			}
		}
	}
	if err := ctx.Close(); err != nil {
		t.Fatal(err)
	}
	// A fresh backend, as a later run would have.
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
	b, err = b.api.NewBackend(0)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if err := b.ValidateBinary(bin); err != nil {
		t.Errorf("ValidateBinary: %v", err)
	}
	ctx2, err := b.LoadContext(bin)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx2.Close()
	g2, err := ctx2.Retrieve("matmul")
	if err != nil {
		t.Fatal(err)
	}
	compare("from binary", run(g2))
}

// TestWeightBandwidth chains L fp16 MatMuls of [1,K]·[K,K] and reports how fast the HTP reads the
// weights on a decode-like (one row) step: bytes of weights ÷ time per execute.
func TestWeightBandwidth(t *testing.T) {
	b := npu(t)
	const K, L, runs = 4096, 8, 20
	ctx, err := b.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	g, err := ctx.NewGraph("chain", fp16Config())
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	prev, err := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: []uint32{1, K}})
	if err != nil {
		t.Fatal(err)
	}
	in := prev
	var out *Tensor
	for l := 0; l < L; l++ {
		// Different weights per layer, so that the compiler cannot share one copy.
		wb := make([]byte, 2*K*K)
		for i := 0; i < K*K; i++ {
			binary.LittleEndian.PutUint16(wb[2*i:], vecops.F16Bits(float32(rng.NormFloat64())/64))
		}
		wt, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("w%d", l), Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{K, K}, Data: wb})
		if err != nil {
			t.Fatal(err)
		}
		typ := uint32(TensorNative)
		if l == L-1 {
			typ = TensorAppRead
		}
		y, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("y%d", l), Type: typ, DataType: DataTypeFloat16, Dims: []uint32{1, K}})
		if err != nil {
			t.Fatal(err)
		}
		if err := g.Node(fmt.Sprintf("mm%d", l), "MatMul", nil, []*Tensor{prev, wt}, []*Tensor{y}); err != nil {
			t.Fatal(err)
		}
		prev, out = y, y
	}
	start := time.Now()
	if err := g.Finalize(); err != nil {
		t.Fatal(err)
	}
	t.Logf("finalize %v", time.Since(start))
	xb := f16(make([]float32, K))
	yb := make([]byte, 2*K)
	ins := []Tensor{*in}
	ins[0].SetBuffer(xb)
	outs := []Tensor{*out}
	outs[0].SetBuffer(yb)
	if err := g.Execute(ins, outs); err != nil { // warm up
		t.Fatal(err)
	}
	start = time.Now()
	for i := 0; i < runs; i++ {
		if err := g.Execute(ins, outs); err != nil {
			t.Fatal(err)
		}
	}
	per := time.Since(start) / runs
	bytes := float64(L * K * K * 2)
	t.Logf("fp16 weights %.0f MB: %v per execute, %.1f GB/s", bytes/1e6, per, bytes/per.Seconds()/1e9)
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}
