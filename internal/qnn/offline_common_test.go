//go:build windows

package qnn

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"golang.org/x/sys/windows"

	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// offlineGraph is a small graph (a MatMul of fp16, a Sigmoid, an Add of a constant) of fixed
// weights, the same on every machine; its inputs and the output CPU computes for them.
func offlineGraph(t *testing.T, c *Context) (*Graph, *Tensor, *Tensor) {
	const K, N = 256, 128
	rng := rand.New(rand.NewPCG(7, 8))
	w := make([]float32, K*N)
	for i := range w {
		w[i] = float32(rng.NormFloat64() / 16)
	}
	g, err := c.NewGraph("offline", offFP16())
	if err != nil {
		t.Fatal(err)
	}
	in, _ := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: []uint32{1, K}})
	wt, _ := g.Tensor(TensorSpec{Name: "w", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{K, N}, Data: offF16(w)})
	mm, _ := g.Tensor(TensorSpec{Name: "mm", Type: TensorNative, DataType: DataTypeFloat16, Dims: []uint32{1, N}})
	sg, _ := g.Tensor(TensorSpec{Name: "sg", Type: TensorNative, DataType: DataTypeFloat16, Dims: []uint32{1, N}})
	out, _ := g.Tensor(TensorSpec{Name: "y", Type: TensorAppRead, DataType: DataTypeFloat16, Dims: []uint32{1, N}})
	for _, n := range []struct {
		name, typ string
		in        []*Tensor
		out       *Tensor
	}{{"mm", "MatMul", []*Tensor{in, wt}, mm}, {"sg", "Sigmoid", []*Tensor{mm}, sg}, {"add", "ElementWiseAdd", []*Tensor{sg, mm}, out}} {
		if err := g.Node(n.name, n.typ, nil, n.in, []*Tensor{n.out}); err != nil {
			t.Fatal(err)
		}
	}
	return g, in, out
}

func offlineWant() (x, y []float32) {
	const K, N = 256, 128
	rng := rand.New(rand.NewPCG(7, 8))
	w := make([]float32, K*N)
	for i := range w {
		w[i] = offFromF16(offF16([]float32{float32(rng.NormFloat64() / 16)}))[0]
	}
	x = make([]float32, K)
	for i := range x {
		x[i] = float32(math.Sin(float64(i)))
	}
	x = offFromF16(offF16(x))
	y = make([]float32, N)
	for j := range N {
		var s float64
		for k := range K {
			s += float64(x[k]) * float64(w[k*N+j])
		}
		y[j] = float32(1/(1+math.Exp(-s)) + s)
	}
	return x, y
}

// TestOfflineCompile compiles offlineGraph on a backend made for an HTP of QV_OFFLINE_ARCH (81)
// and QV_OFFLINE_SOC (0: none) with the front end BONSAIAI_QNN_LIB names (QAIRT's QnnHtp.dll
// with QnnHtpPrepare.dll beside it), and writes the context binary to QV_OFFLINE_OUT.
// BONSAIAI_TEST_QNN_OFFLINE.
func TestOfflineCompile(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_QNN_OFFLINE") == "" {
		t.Skip("BONSAIAI_TEST_QNN_OFFLINE not set")
	}
	a, err := Load("")
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("front end %q", a.BuildID())
	arch, _ := strconv.Atoi(os.Getenv("QV_OFFLINE_ARCH"))
	soc, _ := strconv.Atoi(os.Getenv("QV_OFFLINE_SOC"))
	b, err := a.NewOfflineBackend(uint32(max(arch, 0)|81*b2i(arch == 0)), uint32(soc))
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	c, err := b.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	g, _, _ := offlineGraph(t, c)
	if err := g.Finalize(); err != nil {
		t.Fatalf("finalize: %v", err)
	}
	t.Logf("user driver (HNRD) loaded: %q; QnnHtpPrepare.dll loaded: %v", b.UserDriver(), moduleLoaded("QnnHtpPrepare.dll"))
	bin, err := c.Binary()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(os.Getenv("QV_OFFLINE_OUT"), bin, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("%d bytes written", len(bin))
	if sysLib := filepath.Join(filepath.Dir(os.Getenv(LibEnv)), "QnnSystem.dll"); statOK(sysLib) {
		sys, err := LoadSystem(sysLib)
		if err != nil {
			t.Fatal(err)
		}
		info, err := sys.BinaryInfo(bin)
		if err != nil {
			t.Fatalf("QnnSystem: %v", err)
		}
		t.Logf("QnnSystem %v: build %q, soc %q (model %d), context blob v%v", sys.Version, info.BuildID, info.SocVersion, info.SocModel, info.ContextBlobVersion)
	}
}

func moduleLoaded(name string) bool {
	var h windows.Handle
	n, _ := windows.UTF16PtrFromString(name)
	return windows.GetModuleHandleEx(windows.GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, n, &h) == nil
}

func offF16(v []float32) []byte {
	b := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(b[2*i:], vecops.F16Bits(x))
	}
	return b
}

func offFromF16(b []byte) []float32 {
	v := make([]float32, len(b)/2)
	for i := range v {
		v[i] = vecops.F16Value(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return v
}

func offFP16() HTPGraphConfig {
	c := HTPGraphConfig{Option: HTPGraphPrecision}
	c.U[0] = PrecisionFloat16
	return c
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

func statOK(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}
