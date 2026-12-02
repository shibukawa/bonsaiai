//go:build windows && arm64

package qnn

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/cache"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/dl"
	"github.com/shibukawa/bonsaiai/internal/qnn"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/types"
)

var (
	rtOnce sync.Once
	rtAPI  *qnn.API
	rtB    *qnn.Backend
	rtErr  error
)

// loadRuntime loads QnnHtp.dll (BONSAIAI_QNN_LIB, else the one linked in) once and creates the
// HTP backend the devices share.
func loadRuntime() (*qnn.API, *qnn.Backend, error) {
	rtOnce.Do(func() {
		rtAPI, rtErr = qnn.Load("")
		if rtErr != nil {
			if errors.Is(rtErr, dl.ErrNotFound) {
				rtErr = fmt.Errorf("%w: QNN's HTP front end (%v); set %s to QnnHtp.dll (QAIRT's lib/aarch64-windows-msvc)", types.ErrLibrary, rtErr, qnn.LibEnv)
			}
			return
		}
		rtB, rtErr = rtAPI.NewBackend(0)
	})
	return rtAPI, rtB, rtErr
}

// Enumerate reports the Hexagon NPU when the HTP backend opens on QnnHtp.dll: the one named
// (BONSAIAI_QNN_LIB), else the one linked in, when the Snapdragon's NPU driver brought the Hexagon
// NPU Runtime Driver (hnrdInstalled). Nothing on other machines (an NVIDIA or Ampere Windows on
// Arm), and nothing when neither DLL is there.
func (Provider) Enumerate(context.Context) ([]types.DeviceInfo, error) {
	if os.Getenv(qnn.LibEnv) == "" && (!qnn.Linked() || !hnrdInstalled()) {
		return nil, nil
	}
	api, b, err := loadRuntime()
	if err != nil {
		return nil, err
	}
	name := "Qualcomm Hexagon NPU"
	if len(b.Info) > 0 && b.Info[0].Arch != 0 {
		name = fmt.Sprintf("Qualcomm Hexagon NPU (HTP V%d, VTCM %d MB)", b.Info[0].Arch, b.Info[0].VTCMMB)
	}
	return []types.DeviceInfo{{
		Vendor:  types.VendorQualcomm,
		Backend: "qnn",
		ID:      "htp0",
		Name:    name,
		Path:    b.UserDriver(),
		Caps:    types.CapGraph | types.CapCompile | types.CapHostCoherent | types.CapStrictVerify | types.CapPowerControl,
		Driver:  api.BuildID(),
	}}, nil
}

// Open opens the HTP device, with its performance voted by the power policy (perfOf).
func (Provider) Open(_ context.Context, info types.DeviceInfo, opts backend.Options) (backend.Device, error) {
	api, b, err := loadRuntime()
	if err != nil {
		return nil, err
	}
	perf := perfOf(opts.Power)
	if v := devenv.Value("qnn.perf"); v != "" { // BONSAIAI_DEV=qnn.perf=burst
		perf = qnn.Perf(v)
	}
	qnnlower.Optimization = devenv.Int("qnn.opt", 0) // BONSAIAI_DEV=qnn.opt=3
	if err := b.SetPerf(perf); err != nil {
		return nil, err
	}
	return &device{api: api, b: b, info: info, opts: opts}, nil
}

type device struct {
	api  *qnn.API
	b    *qnn.Backend
	info types.DeviceInfo
	opts backend.Options
}

type buffer struct{ b []byte }

func (b *buffer) Bytes() []byte                 { return b.b }
func (b *buffer) SyncToDevice(int, int) error   { return nil }
func (b *buffer) SyncFromDevice(int, int) error { return nil }
func (b *buffer) Close() error                  { return nil }

// AllocBuffer allocates host memory: QnnGraph_execute copies the buffers in and out.
func (d *device) AllocBuffer(size int, _ types.BufferKind) (backend.Buffer, error) {
	return &buffer{b: make([]byte, size)}, nil
}

func (d *device) Close() error { return nil }

// Compile builds a Core ML program (.mlpackage) as a QNN graph, or reads its compiled context
// from the compile cache. A prebuilt context (NAME.qnn with its description NAME.qnn.json beside
// it: internal/chat's qnn-ARCH packages, Prebuild) is read as it is.
func (d *device) Compile(ctx context.Context, src types.GraphSource) (backend.Graph, error) {
	if src.Format == types.GraphFormatNative && strings.HasSuffix(src.Path, ContextExt) && src.Function == "" {
		m, err := loadContext(d.b, src.Path)
		if err != nil {
			return nil, err
		}
		return newGraph(m, true), nil
	}
	if src.Format != types.GraphFormatNative || !strings.HasSuffix(src.Path, ".mlpackage") || src.Function != "" {
		return nil, fmt.Errorf("qnn: %w: only a Core ML program (.mlpackage, its main function) or a compiled context (%s)", types.ErrUnsupported, ContextExt)
	}
	dir := d.opts.CacheDir
	var key string
	if dir != "" {
		var err error
		if key, err = d.cacheKey(src.Path); err != nil {
			return nil, err
		}
		if m, ok := d.cached(dir, key); ok {
			return newGraph(m, true), nil
		}
	}
	bin, meta, err := d.build(src.Path)
	if err != nil {
		return nil, err
	}
	if dir != "" {
		d.store(dir, key, src.Path, bin, meta)
	}
	m, err := qnnlower.LoadBinary(d.b, bin, meta)
	if err != nil {
		return nil, err
	}
	return newGraph(m, false), nil
}

// cacheKey is the key of the compile cache of the program at path: the program, QnnHtp.dll's
// build, the driver, the HTP's architecture and VTCM, and the compiler's optimization level.
func (d *device) cacheKey(path string) (string, error) {
	digest, err := cache.CachedTreeDigest(d.opts.CacheDir, path)
	if err != nil {
		return "", err
	}
	arch := ""
	if len(d.b.Info) > 0 {
		arch = fmt.Sprint(d.b.Info[0].Arch, "-", d.b.Info[0].VTCMMB)
	}
	return cache.Key([]byte("bonsaiai-qnn-v1"), digest, []byte(d.api.BuildID()), []byte(d.b.UserDriver()), []byte(arch), []byte(fmt.Sprint("opt", qnnlower.Optimization))), nil
}

// build lowers the Core ML program at path to a QNN graph and returns the context the driver
// compiled as a binary, with its description.
func (d *device) build(path string) ([]byte, qnnlower.Meta, error) {
	m, err := qnnlower.OpenPackage(d.b, path)
	if err != nil {
		return nil, qnnlower.Meta{}, &types.BuildError{Err: err}
	}
	// The context the driver compiled keeps the compiler's memory mapped to the NPU: with a
	// model's programs compiled in one process (LFM3-1.7B's 30 graphs) the later ones' weights
	// failed to map ("Could not allocate persistent weights buffer") and ran as graphs that do
	// not exist. Read back from its binary, as from the cache, it does not.
	bin, err := m.Binary()
	meta := m.Meta()
	m.Close()
	if err != nil {
		return nil, qnnlower.Meta{}, err
	}
	return bin, meta, nil
}

// cached reads a compiled context and its description from the cache; a binary the driver
// does not take (another HNRD) is compiled again.
func (d *device) cached(dir, key string) (*qnnlower.Model, bool) {
	bp, ok := cache.Lookup(dir, key, ".qnn")
	if !ok {
		return nil, false
	}
	mp, ok := cache.Lookup(dir, key, ".qnn.json")
	if !ok {
		return nil, false
	}
	bin, err := os.ReadFile(bp)
	if err != nil {
		return nil, false
	}
	raw, err := os.ReadFile(mp)
	if err != nil {
		return nil, false
	}
	var meta qnnlower.Meta
	if json.Unmarshal(raw, &meta) != nil || d.b.ValidateBinary(bin) != nil {
		return nil, false
	}
	m, err := qnnlower.LoadBinary(d.b, bin, meta)
	if err != nil {
		return nil, false
	}
	return m, true
}

// store writes a compiled context to the cache; a failure only costs the next compile.
func (d *device) store(dir, key, source string, bin []byte, meta qnnlower.Meta) {
	raw, err := json.Marshal(meta)
	if err != nil {
		return
	}
	if _, err := cache.Store(dir, key, ".qnn.json", func(tmp string) error { return os.WriteFile(tmp, raw, 0o644) }); err != nil {
		return
	}
	if _, err := cache.Store(dir, key, ".qnn", func(tmp string) error { return os.WriteFile(tmp, bin, 0o644) }); err != nil {
		return
	}
	cache.SetSource(dir, key, source)
}

type graph struct {
	m      *qnnlower.Model
	args   []types.ArgInfo
	cached bool
	mu     sync.Mutex
}

func newGraph(m *qnnlower.Model, cached bool) *graph {
	g := &graph{m: m, cached: cached}
	add := func(kind types.ArgKind, shapes map[string][]int) {
		names := make([]string, 0, len(shapes))
		for n := range shapes {
			names = append(names, n)
		}
		slices.Sort(names)
		for _, n := range names {
			dims := shapes[n]
			size := 2
			for _, x := range dims {
				size *= x
			}
			g.args = append(g.args, types.ArgInfo{Index: len(g.args), Kind: kind, Name: n, Dims: dims,
				DType: types.F16, ModelDType: types.F16, Bytes: size})
		}
	}
	add(types.ArgInput, m.Program.InShape)
	add(types.ArgOutput, m.Program.OutShape)
	return g
}

func (g *graph) Args() []types.ArgInfo { return g.args }
func (g *graph) Cached() bool          { return g.cached }

// Placement: the HTP backend runs a finalized graph on the NPU whole; it has no CPU fallback.
func (g *graph) Placement() types.PlacementReport {
	n := 0
	for _, c := range g.m.Program.Ops {
		n += c
	}
	return types.PlacementReport{Verified: true, Method: "qnn-htp", NPUOps: n}
}

func (g *graph) NewRequest() (backend.Request, error) {
	return &request{g: g, bufs: make([]backend.Buffer, len(g.args))}, nil
}

func (g *graph) Close() error { return g.m.Close() }

type request struct {
	g    *graph
	bufs []backend.Buffer
}

func (r *request) Bind(index int, b backend.Buffer) error {
	if index < 0 || index >= len(r.bufs) {
		return fmt.Errorf("qnn: argument %d out of range", index)
	}
	r.bufs[index] = b
	return nil
}

// Submit runs the graph; QnnGraph_execute returns when it is done.
func (r *request) Submit() (backend.Fence, error) {
	in, out := map[string][]byte{}, map[string][]byte{}
	for i, a := range r.g.args {
		b := r.bufs[i]
		if b == nil {
			return nil, fmt.Errorf("qnn: argument %s not bound", a.Name)
		}
		if a.Kind == types.ArgInput {
			in[a.Name] = b.Bytes()[:a.Bytes]
		} else {
			out[a.Name] = b.Bytes()[:a.Bytes]
		}
	}
	r.g.mu.Lock()
	err := r.g.m.Execute(in, out)
	r.g.mu.Unlock()
	if err != nil {
		return nil, err
	}
	return done{}, nil
}

func (r *request) Close() error { return nil }

type done struct{}

func (done) Wait(context.Context) error { return nil }
func (done) Done() (bool, error)        { return true, nil }

// perfOf is the HTP performance vote of a power policy. Only burst changed the speed on a
// Snapdragon X2 Plus (HNRD 2.41: 8 × 4096² weights, fp16 −9 %, int4 −36 %); the default leaves
// the driver's DCVS to decide (power over speed).
func perfOf(p types.PowerPolicy) qnn.Perf {
	switch p {
	case types.PowerLow:
		return qnn.PerfSaver
	case types.PowerBalanced:
		return qnn.PerfBalanced
	case types.PowerPerformance:
		return qnn.PerfBurst
	}
	return qnn.PerfDefault
}

// hnrdInstalled is whether a driver in the driver store carries the Hexagon NPU Runtime Driver
// (the Snapdragon NPU driver's HTP\HtpUsrDrv.dll, qcnspmcdm*.inf_arm64_*).
func hnrdInstalled() bool {
	root := os.Getenv("SystemRoot")
	if root == "" {
		root = `C:\Windows`
	}
	found, _ := filepath.Glob(filepath.Join(root, "System32", "DriverStore", "FileRepository", "*", "HTP", "HtpUsrDrv.dll"))
	return len(found) > 0
}
