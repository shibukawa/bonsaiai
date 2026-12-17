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
	"time"

	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/cache"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/dl"
	"github.com/shibukawa/bonsaiai/internal/mapped"
	"github.com/shibukawa/bonsaiai/internal/qnn"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/types"
)

var liveOnce sync.Once

var (
	rtOnce sync.Once
	rtAPI  *qnn.API
	rtErr  error

	// the HTP backend the devices share, made again after the last device closed with no graph
	// left (rtGraphs) once a graph ran on it (rtUsed): its process domain on the HTP goes with
	// it. Closing every context of gpt-oss-20b did not give all of the domain's room back: the
	// same model loaded again in the process (bonsaiaid's engine, another client's settings)
	// then could not map a long prompt's cache ("Current PD has ~2811 MB in use")
	rtMu     sync.Mutex
	rtB      *qnn.Backend
	rtDevs   int
	rtGraphs int
	rtUsed   bool
)

// loadRuntime loads QnnHtp.dll (BONSAIAI_QNN_LIB, else the one linked in) once and creates the
// HTP backend the devices share, unless it is there.
func loadRuntime() (*qnn.API, *qnn.Backend, error) {
	rtOnce.Do(func() {
		rtAPI, rtErr = qnn.Load("")
		if rtErr != nil && errors.Is(rtErr, dl.ErrNotFound) {
			rtErr = fmt.Errorf("%w: QNN's HTP front end (%v); set %s to QnnHtp.dll (QAIRT's lib/aarch64-windows-msvc)", types.ErrLibrary, rtErr, qnn.LibEnv)
		}
	})
	if rtErr != nil {
		return nil, nil, rtErr
	}
	rtMu.Lock()
	defer rtMu.Unlock()
	if rtB == nil {
		b, err := rtAPI.NewBackend(0)
		if err != nil {
			return nil, nil, err
		}
		rtB = b
	}
	return rtAPI, rtB, nil
}

// holdRuntime is loadRuntime's backend held as a device holds it until release is called: it is
// not freed under a caller that uses it outside a device (ValidateContext).
func holdRuntime() (b *qnn.Backend, release func(), err error) {
	_, b, err = loadRuntime()
	if err != nil {
		return nil, nil, err
	}
	rtMu.Lock()
	rtDevs++
	rtMu.Unlock()
	return b, func() {
		rtMu.Lock()
		rtDevs--
		releaseRuntimeLocked()
		rtMu.Unlock()
	}, nil
}

// releaseRuntimeLocked frees the backend when no device and no graph is left on it and a graph ran on
// it (rtUsed): the next load starts on a new process domain.
func releaseRuntimeLocked() {
	if rtB == nil || rtDevs > 0 || rtGraphs > 0 || !rtUsed || devenv.IsOff("qnn.renew") {
		return
	}
	rtB.Close()
	rtB, rtUsed = nil, false
}

// Enumerate reports the Hexagon NPU when the HTP backend opens on QnnHtp.dll: the one named
// (BONSAIAI_QNN_LIB), else the one linked in, when the Snapdragon's NPU driver brought the Hexagon
// NPU Runtime Driver (hnrdInstalled). Nothing on other machines (an NVIDIA or Ampere Windows on
// Arm), and nothing when neither DLL is there. Found once (enumerated); the backend it made is
// closed again unless a device or a graph holds it.
func (Provider) Enumerate(context.Context) ([]types.DeviceInfo, error) {
	enumOnce.Do(func() { enumInfo, enumErr = enumerate() })
	return slices.Clone(enumInfo), enumErr
}

var (
	enumOnce sync.Once
	enumInfo []types.DeviceInfo
	enumErr  error
)

// enumerate is Enumerate's devices. A backend held only for them takes a process domain on the
// HTP, which ggml's graphs in another session then go without: gpt-oss-20b's cache of 131072
// positions on ggml's graphs ended the DSP's session (dspqueue_read 0xd) when its process and two
// others (bonsaiaid serve, bonsaiai-dev) held one each, not with its own alone, nor with four
// others' alone (docs/design/qualcomm-hexagon.md, "The HTP session's room").
func enumerate() ([]types.DeviceInfo, error) {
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
	info := []types.DeviceInfo{{
		Vendor:  types.VendorQualcomm,
		Backend: "qnn",
		ID:      "htp0",
		Name:    name,
		Path:    b.UserDriver(),
		Caps:    types.CapGraph | types.CapCompile | types.CapHostCoherent | types.CapStrictVerify | types.CapPowerControl,
		Driver:  api.BuildID(),
	}}
	if !devenv.IsOff("qnn.enumfree") { // BONSAIAI_DEV=qnn.enumfree=off keeps it (as before)
		rtMu.Lock()
		if rtB != nil && rtDevs == 0 && rtGraphs == 0 {
			rtB.Close()
			rtB, rtUsed = nil, false
		}
		rtMu.Unlock()
	}
	return info, nil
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
	// the HTP compiler's highest optimization by default: LFM3-1.7B's integer path (int8 weights,
	// 16 bit activations) 36.4 → 42.9 tokens/s a short answer, 36.5 → 49.5 after 5.5K tokens, its
	// 5508 tokens of prompt 7.4 → 5.1 s, at a longer first compile (BONSAIAI_DEV=qnn.opt=N)
	qnnlower.Optimization = OptLevel()
	if us := devenv.Int("qnn.poll", 0); us > 0 { // BONSAIAI_DEV=qnn.poll=US (with qnn.perf=poll)
		qnn.PollMicros = uint32(us)
	}
	d := &device{api: api, b: b, info: info, opts: opts, perf: perf}
	if err := votes.open(b, d); err != nil {
		return nil, err
	}
	if devenv.On("qnn.live") { // BONSAIAI_DEV=qnn.live: the shared memory held, as it changes
		liveOnce.Do(func() {
			go func() {
				var last int64 = -1
				for range time.Tick(time.Second) {
					regs, bytes := qnn.SharedLive()
					if regs != last {
						fmt.Fprintf(os.Stderr, "qnn: %d registrations of shared memory, %d MiB\n", regs, bytes>>20)
						last = regs
					}
				}
			}()
		})
	}
	rtMu.Lock()
	rtDevs++
	rtMu.Unlock()
	return d, nil
}

// votes are the performance votes of the devices open: the backend takes the strongest of them
// (an image model's burst while it is open beside a chat's polling), again when one closes.
var votes = &perfVotes{held: map[*device]qnn.Perf{}}

type perfVotes struct {
	mu   sync.Mutex
	held map[*device]qnn.Perf
}

// perfRank orders the votes from the weakest: the one of the most rank wins.
func perfRank(p qnn.Perf) int {
	switch p {
	case qnn.PerfSaver:
		return 1
	case qnn.PerfBalanced:
		return 2
	case qnn.PerfDefault:
		return 3
	case qnn.PerfPoll:
		return 4
	case qnn.PerfHigh:
		return 5
	case qnn.PerfBurstIdle:
		return 6
	case qnn.PerfBurst:
		return 7
	}
	return 0
}

func (v *perfVotes) apply(b *qnn.Backend) error {
	best, rank := qnn.PerfPoll, -1
	for _, p := range v.held {
		if r := perfRank(p); r > rank {
			best, rank = p, r
		}
	}
	return b.SetPerf(best)
}

func (v *perfVotes) open(b *qnn.Backend, d *device) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.held[d] = d.perf
	if err := v.apply(b); err != nil {
		delete(v.held, d)
		return err
	}
	return nil
}

func (v *perfVotes) close(b *qnn.Backend, d *device) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if _, ok := v.held[d]; !ok {
		return nil
	}
	delete(v.held, d)
	return v.apply(b)
}

type device struct {
	api    *qnn.API
	b      *qnn.Backend
	info   types.DeviceInfo
	opts   backend.Options
	perf   qnn.Perf // its vote (votes)
	closed bool     // under rtMu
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

// Close takes back its performance vote, and lets the backend go when it was the last device
// and its graphs are closed (releaseRuntimeLocked).
func (d *device) Close() error {
	err := votes.close(d.b, d)
	rtMu.Lock()
	defer rtMu.Unlock()
	if d.closed {
		return err
	}
	d.closed = true
	rtDevs--
	releaseRuntimeLocked()
	return err
}

// Compile builds a Core ML program (.mlpackage) as a QNN graph, or reads its compiled context
// from the compile cache. A prebuilt context (NAME.qnn with its description NAME.qnn.json beside
// it: internal/chat's qnn-ARCH packages, internal/qnn/qnnprep) is read as it is.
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
	parts := [][]byte{[]byte("bonsaiai-qnn-v1"), []byte(fmt.Sprint("lowering", qnnlower.FormatVersion)), digest, []byte(d.api.BuildID()), []byte(d.b.UserDriver()), []byte(arch), []byte(fmt.Sprint("opt", qnnlower.Optimization))}
	if r := qnnlower.RulesKey(path); r != "" {
		// the lowerings of this architecture's programs (qnnlower.RootDivide, ExpFloor): the
		// other programs keep their keys
		parts = append(parts, []byte(r))
	}
	return cache.Key(parts...), nil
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
	bp, ok := cache.Lookup(dir, key, ContextExt)
	if !ok {
		return nil, false
	}
	mp, ok := cache.Lookup(dir, key, MetaExt)
	if !ok {
		return nil, false
	}
	// mapped, not read into Go's heap: QnnContext_createFromBinary takes its own copy (gpt-oss-20b's
	// 78 contexts of 4.5 GB read left 2.2 GB of the process's memory to the collector)
	f, err := mapped.View(bp)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	bin := f.Bytes()
	raw, err := os.ReadFile(mp)
	if err != nil {
		return nil, false
	}
	var meta qnnlower.Meta
	if json.Unmarshal(raw, &meta) != nil {
		return nil, false
	}
	if meta.ImageRules != 0 && meta.ImageRules != qnnlower.ImageRulesVersion {
		return nil, false // built with an image model's rules of another version
	}
	if _, ok := cache.Lookup(dir, key, validSuffix); !ok {
		if d.b.ValidateBinary(bin) != nil {
			return nil, false
		}
		markValid(dir, key)
	}
	m, err := qnnlower.LoadBinary(d.b, bin, meta)
	if err != nil {
		return nil, false
	}
	return m, true
}

// validSuffix marks a context of the compile cache the driver takes (QnnContext_validateBinary),
// written when it is compiled (bonsaiai models prepare) or first checked, so that it is checked
// once: the key names the driver, HNRD and the HTP, and the check took about 1 s of each load of
// an image model's stage of 1024 x 1024 (Anima's VAE, loaded for each picture), as long as
// reading the context back. A context the marker vouches for that does not load is compiled again.
const validSuffix = ".qnn.valid"

// markValid writes key's validSuffix; a failure only costs a check.
func markValid(dir, key string) {
	cache.Store(dir, key, validSuffix, func(tmp string) error { return os.WriteFile(tmp, nil, 0o644) })
}

// store writes a compiled context to the cache; a failure only costs the next compile.
func (d *device) store(dir, key, source string, bin []byte, meta qnnlower.Meta) {
	raw, err := json.Marshal(meta)
	if err != nil {
		return
	}
	if _, err := cache.Store(dir, key, MetaExt, func(tmp string) error { return os.WriteFile(tmp, raw, 0o644) }); err != nil {
		return
	}
	if _, err := cache.Store(dir, key, ContextExt, func(tmp string) error { return os.WriteFile(tmp, bin, 0o644) }); err != nil {
		return
	}
	markValid(dir, key) // this driver compiled it
	cache.SetSource(dir, key, source)
}

type graph struct {
	shared   []*sharedBuffer // the memory of AllocInput and AllocOutput, closed with the graph
	borrowed []*sharedBuffer // other graphs' shared memory registered with this one
	m        *qnnlower.Model
	closed   bool // under rtMu
	args     []types.ArgInfo
	cached   bool
	mu       sync.Mutex
}

func newGraph(m *qnnlower.Model, cached bool) *graph {
	rtMu.Lock()
	rtGraphs++
	rtUsed = true
	rtMu.Unlock()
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

func (g *graph) Close() error {
	regsMu.Lock()
	g.mu.Lock()
	own := g.shared
	g.shared = nil
	g.mu.Unlock()
	for _, b := range own {
		b.closeLocked()
	}
	for _, b := range g.borrowed { // other graphs' memory registered with this one
		if s := b.regs[g]; s != nil {
			s.Close()
			delete(b.regs, g)
		}
	}
	regsMu.Unlock()
	g.shared, g.borrowed = nil, nil
	err := g.m.Close()
	rtMu.Lock()
	if !g.closed {
		g.closed = true
		rtGraphs--
		releaseRuntimeLocked()
	}
	rtMu.Unlock()
	return err
}

// sharedBuffer is an input's or output's memory shared with the HTP (rpcmem registered with the
// graph's context: qnn.Shared), which a run of the graph reads or writes in place. Bound to
// another graph it is copied in or out as any buffer.
type sharedBuffer struct {
	s    *qnn.Shared
	g    *graph
	regs map[*graph]*qnn.Shared // registered with other graphs' contexts (the caches' chunks: the
	// attention programs of the step's and the prompt's), under regsMu
}

// regsMu guards the registrations of the shared buffers with other graphs.
var regsMu sync.Mutex

// closeLocked deregisters the buffer from every graph and frees it (regsMu held).
func (b *sharedBuffer) closeLocked() error {
	// dropped from the graphs' lists too: a session's caches' chunks come and go (longer chunks
	// for a longer prompt) while a model lingers loaded
	b.g.mu.Lock()
	b.g.shared = slices.DeleteFunc(b.g.shared, func(x *sharedBuffer) bool { return x == b })
	b.g.mu.Unlock()
	for g, s := range b.regs {
		if s != nil { // nil: its registration failed, copied instead
			g.borrowed = slices.DeleteFunc(g.borrowed, func(x *sharedBuffer) bool { return x == b })
			s.Close()
		}
		delete(b.regs, g)
	}
	return b.s.Close()
}

// in is the buffer's registration with g's context: its own, or one made for g on the first
// run that binds it (the same rpcmem); nil where g's argument takes another shape.
func (b *sharedBuffer) in(g *graph, name string) *qnn.Shared {
	if g == b.g {
		return b.s
	}
	regsMu.Lock()
	defer regsMu.Unlock()
	if s, ok := b.regs[g]; ok {
		return s
	}
	s, err := g.m.RegisterShared(name, b.s)
	if err != nil {
		s = nil // copied, as a buffer of the device's
	}
	if b.regs == nil {
		b.regs = map[*graph]*qnn.Shared{}
	}
	b.regs[g] = s
	if s != nil {
		g.borrowed = append(g.borrowed, b)
	}
	return s
}

func (b *sharedBuffer) Bytes() []byte                 { return b.s.Bytes() }
func (b *sharedBuffer) SyncToDevice(int, int) error   { return nil }
func (b *sharedBuffer) SyncFromDevice(int, int) error { return nil }
func (b *sharedBuffer) Close() error {
	regsMu.Lock()
	defer regsMu.Unlock()
	return b.closeLocked()
}

// AllocInput is the input's memory shared with the HTP (the caches among them: LFM3-1.7B's whole
// program of 512 copied 9 MB in each call as client buffers); nil (a buffer of the device's)
// where the driver has no shared memory or BONSAIAI_DEV=qnn.shared=0.
func (g *graph) AllocInput(index int) (backend.Buffer, error) { return g.allocShared(index) }

// AllocOutput is the output's memory shared with the HTP, as AllocInput.
func (g *graph) AllocOutput(index int) (backend.Buffer, error) { return g.allocShared(index) }

func (g *graph) allocShared(index int) (backend.Buffer, error) {
	if index < 0 || index >= len(g.args) || devenv.Value("qnn.shared") == "0" {
		return nil, nil
	}
	s, err := g.m.NewShared(g.args[index].Name)
	if err != nil {
		return nil, nil // a buffer of the device's, copied
	}
	b := &sharedBuffer{s: s, g: g}
	g.mu.Lock()
	g.shared = append(g.shared, b)
	g.mu.Unlock()
	return b, nil
}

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
	var shared map[string]*qnn.Shared
	for i, a := range r.g.args {
		b := r.bufs[i]
		if b == nil {
			return nil, fmt.Errorf("qnn: argument %s not bound", a.Name)
		}
		if sb, ok := b.(*sharedBuffer); ok {
			if s := sb.in(r.g, a.Name); s != nil {
				if shared == nil {
					shared = map[string]*qnn.Shared{}
				}
				shared[a.Name] = s
				continue
			}
		}
		if a.Kind == types.ArgInput {
			in[a.Name] = b.Bytes()[:a.Bytes]
		} else {
			out[a.Name] = b.Bytes()[:a.Bytes]
		}
	}
	r.g.mu.Lock()
	err := r.g.m.ExecuteShared(in, out, shared)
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

// perfOf is the HTP performance vote of a power policy. What a vote buys on a Snapdragon X2
// Plus (HNRD 2.41) is mostly the RPC's polling: without it the host learns about 1.5 ms late that
// a call is done, and a step of a chat model split at its attention makes 13 calls. The default
// polls up to 4 ms (qnn.PerfPoll, PollMicros) and leaves the clocks to the driver's DCVS: about
// as fast as burst and no more energy a token than no vote (docs/design/performance.md).
// PowerPerformance takes burst (the highest clocks and polling: +10 % speed, +6 to 31 % energy
// a token); PowerLow the saver's, which no more than no vote.
func perfOf(p types.PowerPolicy) qnn.Perf {
	switch p {
	case types.PowerLow:
		return qnn.PerfSaver
	case types.PowerBalanced:
		return qnn.PerfBalanced
	case types.PowerPerformance:
		return qnn.PerfBurst
	}
	return qnn.PerfPoll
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
