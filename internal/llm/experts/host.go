package experts

import (
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/mem"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// MXFP4 names a layer's experts in a checkpoint of OCP's MXFP4, every expert of the layer in one
// tensor (gpt-oss): the gate and up projections interleaved along their rows (the gate the even
// rows), (experts, 2·inter, hidden/32, 16) bytes and (experts, 2·inter, hidden/32) scales, the
// down projection (experts, hidden, inter/32, 16) and (experts, hidden, inter/32), their biases
// (experts, 2·inter) and (experts, hidden), none when their names are empty (Qwen3.6's experts,
// which bonsaiai-dev mxfp4 writes in this form).
//
// Router and Norm name the layer's router (experts, hidden) with its bias RouterBias (none when
// empty) and the norm before it (hidden), its weight plus NormOffset (1 for a zero centered norm),
// from which the host guesses the next layer's experts (prefetcher); gpt-oss's records have none
// and the names are gpt-oss's.
//
// ChoiceBias names a bias of the layer (experts) added to the scores to choose the experts and
// not to weigh them (LFM2-MoE's expert_bias, experts.Routing.Bias), none when empty.
type MXFP4 struct {
	GateUpBlocks string  `json:"gate_up_blocks"`
	GateUpScales string  `json:"gate_up_scales"`
	GateUpBias   string  `json:"gate_up_bias,omitempty"`
	DownBlocks   string  `json:"down_blocks"`
	DownScales   string  `json:"down_scales"`
	DownBias     string  `json:"down_bias,omitempty"`
	Router       string  `json:"router,omitempty"`
	RouterBias   string  `json:"router_bias,omitempty"`
	Norm         string  `json:"norm,omitempty"`
	NormOffset   float64 `json:"norm_offset,omitempty"`
	ChoiceBias   string  `json:"choice_bias,omitempty"`
	// Format is the experts' weights' form: "" (MXFP4), FormatNVFP4 or FormatQ8. The names of
	// the blocks and scales are then those of the form's values and scales (mxfp4.RowsNV,
	// mxfp4.RowsQ8), with the gate and up rows interleaved as MXFP4's.
	Format string `json:"format,omitempty"`
	// RouterSigmoid has the guess of the next layer's experts (prefetcher) score them as the
	// routing does where the bias is added to the sigmoid of the logits (Inkling 2's), not to
	// the logits: the guess's top 8 held 75.7 % of Inkling-2-Mini's experts, 72.4 % without.
	RouterSigmoid bool `json:"router_sigmoid,omitempty"`
	// GateUpFactor and DownFactor name NVFP4's factors of each expert's tensors (experts) F32.
	GateUpFactor string `json:"gate_up_factor,omitempty"`
	DownFactor   string `json:"down_factor,omitempty"`
}

// The forms of the experts' weights besides MXFP4 (MXFP4.Format).
const (
	// FormatNVFP4 is NVFP4 (mxfp4.RowsNV): MXFP4's values, an FP8 E4M3 scale every 16 values
	// (2 bytes a block of 32), and a factor of each expert's tensor (Inkling 2's).
	FormatNVFP4 = "nvfp4"
	// FormatQ8 is int8 by blocks of 32 with an fp16 scale a block (mxfp4.RowsQ8): Inkling 2's
	// MXFP8 experts as the host runs them.
	FormatQ8 = "q8"
	// FormatQ2 is 2 bits a weight by blocks of 32 with an fp16 scale a block (mxfp4.RowsQ2): an
	// expert in 2.5 bits a weight, where a model's experts do not fit in memory (Inkling-2-Mini's
	// on 16 GB). Told from NVFP4 by its scales' F16 (FormatNVFP4OrQ8).
	FormatQ2 = "q2"
	// FormatQ3 is 3 bits a weight by blocks of 32 with an fp16 scale (mxfp4.RowsQ3): 3.5 bits a
	// weight. Told from Q8 by its scales' F16 (its values I8 in name: bytes).
	FormatQ3 = "q3"
	// FormatNVFP4OrQ8 is FormatNVFP4 or FormatQ8 by the values' type in the checkpoint (U8 or
	// I8): a record of the same names for either (Inkling 2's derived checkpoint, whose layers
	// of MXFP8 in the release are Q8), its factors read only for NVFP4.
	FormatNVFP4OrQ8 = "nvfp4|q8"
)

// resolveFormat is n's forms of its gate and up and of its down projection, FormatNVFP4OrQ8
// resolved by each one's values' and scales' types (dtype): U8 values NVFP4 (U8 scales) or Q2
// (F16 scales), I8 ones Q8. The two may differ (a model's 2 bit gate and up beside a down of 4).
func resolveFormat(n MXFP4, dtype func(string) string) (gate, down string, err error) {
	if n.Format != FormatNVFP4OrQ8 {
		return n.Format, n.Format, nil
	}
	of := func(values, scales string) (string, error) {
		switch t := dtype(values); t {
		case "U8":
			if dtype(scales) == "F16" {
				return FormatQ2, nil
			}
			return FormatNVFP4, nil
		case "I8":
			if dtype(scales) == "F16" {
				return FormatQ3, nil
			}
			return FormatQ8, nil
		default:
			return "", fmt.Errorf("experts: %s is %q, neither NVFP4's or Q2's U8 nor Q8's or Q3's I8", values, t)
		}
	}
	if gate, err = of(n.GateUpBlocks, n.GateUpScales); err == nil {
		down, err = of(n.DownBlocks, n.DownScales)
	}
	return gate, down, err
}

// ActGptOss is gpt-oss's gated unit: the gate clamped to Limit, the up to ±Limit,
// gate·sigmoid(Alpha·gate)·(up+1).
const ActGptOss = "gptoss"

// ActSiLU is the SwiGLU of most experts (Qwen3.6): silu(gate)·up.
const ActSiLU = "silu"

// ActSoftcap is Inkling 2's SwiGLU with soft caps (Inkling2LoopSoftcappedSwiGLU):
// GateCap·tanh(gate/GateCap)·sigmoid(gate)·UpCap·tanh(up/UpCap).
const ActSoftcap = "softcap_swiglu"

// Act is the experts' gated unit.
type Act struct {
	Kind    string  `json:"kind"`
	Alpha   float64 `json:"alpha,omitempty"`
	Limit   float64 `json:"limit,omitempty"`
	GateCap float64 `json:"gate_cap,omitempty"`
	UpCap   float64 `json:"up_cap,omitempty"`
}

// HostRecord is the experts the host runs on its CPU from the checkpoint as it is
// (llm.HostRouted): the checkpoint (its model.safetensors.index.json, or one file), each layer's
// tensors and the gated unit.
type HostRecord struct {
	Checkpoint string        `json:"checkpoint"`
	Layers     map[int]MXFP4 `json:"layers"`
	Act        Act           `json:"act"`
}

type hostLayer struct {
	format         string // MXFP4.Format: its gate and up projection's
	dformat        string // its down projection's (resolveFormat: another form where a checkpoint has it)
	gw, ge, dw, de []byte // every expert's blocks and scales, mapped
	gb, db         []float32
	cb             []float32 // the bias of the choice (MXFP4.ChoiceBias), nil for none
	gf, df         []float32 // NVFP4's factors of each expert's tensors
	// the same four tensors in their file, for reading an expert's ranges whole (Host.readIn)
	src [4]io.ReaderAt
	// nocache mirrors src via F_NOCACHE file descriptors (darwin) for cold expert reads
	nocache [4]io.ReaderAt
	// seen is, by expert, when its ranges were last found in memory or read (Host.fresh), in
	// nanoseconds: made with the layer, since the readers, the prefetcher and the rows' runs ask
	// and tell it at once (made on first use, a reader could see the slice half written)
	seen []atomic.Int64
}

// probe asks whether a range is in memory (mem.Probe): a variable for the tests to have every
// expert read (TestHostColdReads), whatever the page cache holds.
var probe = mem.Probe

// residentFor is how long an expert found in memory, or read, is taken to be there without
// asking again: the system drops the pages used longest ago, and a second after its use an
// expert is far from those (Qwen3.6-35B-A3B on 16 GB reads 0.4 GB a second into 6 GB).
const residentFor = time.Second

// fresh reports whether expert e was found in memory or read within residentFor.
func (hl *hostLayer) fresh(e int, now int64) bool {
	return hl.seen != nil && now-hl.seen[e].Load() < int64(residentFor) // nil: a test's layer
}

// saw records that expert e's ranges are in memory now.
func (hl *hostLayer) saw(e, experts int, now int64) {
	if hl.seen != nil {
		hl.seen[e].Store(now)
	}
}

// arrays are the layer's four mapped tensors with an expert's bytes in each and its reader.
func (hl *hostLayer) arrays(sh Shape) [4]struct {
	b   []byte
	n   int
	src io.ReaderAt
} {
	n := hl.sizes(sh)
	return [4]struct {
		b   []byte
		n   int
		src io.ReaderAt
	}{{hl.gw, n[0], hl.src[0]}, {hl.ge, n[1], hl.src[1]}, {hl.dw, n[2], hl.src[2]}, {hl.de, n[3], hl.src[3]}}
}

// sizes are an expert's bytes of the gate and up values and scales and of the down ones, in the
// layer's form.
func (hl *hostLayer) sizes(sh Shape) [4]int {
	g, d := formatSizes(hl.format, sh), formatSizes(hl.dformat, sh)
	return [4]int{g[0], g[1], d[2], d[3]}
}

func formatSizes(format string, sh Shape) [4]int {
	H, I := sh.Hidden, sh.Inter
	switch format {
	case FormatNVFP4:
		return [4]int{2 * I * H / 2, 2 * I * H / 16, H * I / 2, H * I / 16}
	case FormatQ8:
		return [4]int{2 * I * H, 2 * I * H / 16, H * I, H * I / 16}
	case FormatQ2:
		return [4]int{2 * I * H / 4, 2 * I * H / 16, H * I / 4, H * I / 16}
	case FormatQ3:
		return [4]int{2 * I * H * 3 / 8, 2 * I * H / 16, H * I * 3 / 8, H * I / 16}
	}
	return [4]int{2 * I * H / 2, 2 * I * H / 32, H * I / 2, H * I / 32}
}

// rows writes into out the products of rows [lo, hi) of expert e's gate and up projection (gate)
// or down projection with v: w and s are the expert's values and scales of that projection.
func (hl *hostLayer) rows(out []float32, w, s []byte, e int, gate bool, lo, hi, cols int, v *mxfp4.Vec) {
	nb := cols / mxfp4.Block
	format := hl.format
	if !gate {
		format = hl.dformat
	}
	switch format {
	case FormatNVFP4:
		g := hl.df[e]
		if gate {
			g = hl.gf[e]
		}
		mxfp4.RowsNV(out, w[lo*nb*16:hi*nb*16], s[lo*nb*2:hi*nb*2], g, v)
	case FormatQ8:
		mxfp4.RowsQ8(out, w[lo*nb*mxfp4.Block:hi*nb*mxfp4.Block], s[lo*nb*2:hi*nb*2], v)
	case FormatQ2:
		mxfp4.RowsQ2(out, w[lo*nb*8:hi*nb*8], s[lo*nb*2:hi*nb*2], v)
	case FormatQ3:
		mxfp4.RowsQ3(out, w[lo*nb*12:hi*nb*12], s[lo*nb*2:hi*nb*2], v)
	default:
		mxfp4.Rows(out, w[lo*nb*16:hi*nb*16], s[lo*nb:hi*nb], v)
	}
}

// Host runs layers' experts on the CPU (internal/mxfp4), reading their weights from the
// checkpoint mapped into memory: they are not copied, and the system may drop the pages of experts
// no row chose for a while and read them again.
type Host struct {
	shape   Shape
	act     Act
	files   []*safetensors.File
	ncFiles []*os.File // F_NOCACHE descriptors mirroring files (darwin), closed by Close
	layers  map[int]*hostLayer
	// canon is, by layer, the first layer holding the same tensors (a looped model's passes,
	// Inkling 2's: hostLayer shared), by which the usage, the wiring and the memory are counted
	canon   map[int]int
	warm    sync.WaitGroup
	stop    chan struct{}
	mu      sync.Mutex
	locked  [][]byte    // the spans wired (Host.wire), unwired by Close
	usage   *Usage      // how often each expert ran (rows), added by Close to Placement.Usage
	usageTo string      // Placement.Usage
	place   *placer     // the experts wired by use, when they are not all (Placement)
	pre     *prefetcher // the next layer's experts guessed and brought in, when not all are wired
	first   int         // the first layer held
	// zeros in place of the biases of experts that have none (hostLayer.gb, db nil)
	zeroGate, zeroDown []float32
	// runRow's arrays (*rowBufs), kept for the next token: made anew they were 217 KB a layer of
	// gpt-oss-20b, and the collector's clearing and returning of them 16 % of the experts' CPU
	rowBufs  syncx.Pool[rowBufs]
	coldBufs syncx.Pool[[]byte] // per-expert scratch buffers for F_NOCACHE cold reads
	// npu runs hot multi-row prefill experts on the Neural Engine (EnablePrefillNPU), nil otherwise
	npu *hostPrefill
	// minRatio (BONSAIAI_DEV=moe.min-ratio=R, default 0) skips trailing experts whose weight < R*w[0]
	minRatio float32
	// noCacheMax (BONSAIAI_DEV=moe.nocache=N, default 2, 0 disables) reads cold experts whose
	// layer usage count <= N via F_NOCACHE into scratch buffers to avoid polluting page cache.
	noCacheMax uint32

	// foreground read priority: prefetcher yields while foreground reads are active
	fgActive atomic.Int32
	fgMu     sync.Mutex
	fgCond   *sync.Cond

	// for BONSAIAI_DEV's moe.time: the bytes of the experts a row ran, and those of them not in memory
	// when it chose them (read from the disk for it)
	// reads: the experts are not all wired, and a run reads the ones it chose that are not in
	// memory whole from the file before it touches them (readIn)
	reads            bool
	debug            bool
	dbgNeed, dbgMiss atomic.Int64
	// the rows' runs whose experts were all in memory and the others', and their time (ns)
	dbgIn, dbgOut, dbgInTime, dbgOutTime atomic.Int64
	dbgRead                              atomic.Int64 // the bytes readChosen read
	times                                *runTimes    // BONSAIAI_DEV's moe.time: a row's layers by what their experts were
	trace                                *traceFile   // BONSAIAI_DEV's moe.trace=FILE: every row's experts
}

// OpenHost maps the experts of rec, all of them wired when they fit (Host.wiring).
func OpenHost(rec *HostRecord, sh Shape) (*Host, error) { return OpenHostWith(rec, sh, Placement{}) }

// OpenHostWith maps the experts of rec, wiring them as p says when they do not all fit.
func OpenHostWith(rec *HostRecord, sh Shape, p Placement) (*Host, error) {
	h := &Host{shape: sh, act: rec.Act, layers: map[int]*hostLayer{}, debug: DebugTime(), noCacheMax: 2}
	h.fgCond = sync.NewCond(&h.fgMu)
	if rec.Act.Kind != ActGptOss && rec.Act.Kind != ActSiLU && rec.Act.Kind != ActSoftcap {
		return nil, fmt.Errorf("experts: the gated unit %q is not one the host runs", rec.Act.Kind)
	}
	files := map[string]*safetensors.File{}
	ncFiles := map[string]*os.File{}
	open := func(name string) (*safetensors.File, error) {
		path, err := shardOf(rec.Checkpoint, name)
		if err != nil {
			return nil, err
		}
		if f := files[path]; f != nil {
			return f, nil
		}
		f, err := safetensors.Open(path)
		if err != nil {
			return nil, err
		}
		files[path] = f
		h.files = append(h.files, f)
		if ncf, ncErr := openNoCache(path); ncErr == nil && ncf != nil {
			ncFiles[path] = ncf
			h.ncFiles = append(h.ncFiles, ncf)
		}
		return f, nil
	}
	mapped := func(name string, want int) ([]byte, io.ReaderAt, io.ReaderAt, error) {
		f, err := open(name)
		if err != nil {
			return nil, nil, nil, err
		}
		b, err := f.Map(name)
		if err == nil && len(b) != want {
			err = fmt.Errorf("experts: %s has %d bytes, want %d", name, len(b), want)
		}
		if err != nil {
			return nil, nil, nil, err
		}
		sec, _, err := f.Section(name)
		if err != nil {
			return nil, nil, nil, err
		}
		var nc io.ReaderAt
		if path, pErr := shardOf(rec.Checkpoint, name); pErr == nil {
			if ncf := ncFiles[path]; ncf != nil && sec != nil {
				_, off, sz := sec.Outer()
				nc = io.NewSectionReader(ncf, off, sz)
			}
		}
		return b, sec, nc, nil
	}
	floats := func(name string, want int) ([]float32, error) {
		if name == "" {
			return nil, nil // no bias
		}
		f, err := open(name)
		if err != nil {
			return nil, err
		}
		v, err := f.Float32(name)
		if err == nil && len(v) != want {
			err = fmt.Errorf("experts: %s has %d values, want %d", name, len(v), want)
		}
		return v, err
	}
	E, H, I := sh.Experts, sh.Hidden, sh.Inter
	h.canon = map[int]int{}
	byNames := map[MXFP4]int{} // the first layer of each record
	for _, l := range slices.Sorted(maps.Keys(rec.Layers)) {
		n := rec.Layers[l]
		if c, ok := byNames[n]; ok {
			h.layers[l], h.canon[l] = h.layers[c], c // another pass over the same weights
			continue
		}
		byNames[n], h.canon[l] = l, l
		dtype := func(name string) string {
			f, err := open(name)
			if err != nil {
				return ""
			}
			t, _ := f.Lookup(name)
			return t.DType
		}
		var err error
		var down string
		if n.Format, down, err = resolveFormat(n, dtype); err != nil {
			h.Close()
			return nil, err
		}
		for _, f := range []string{n.Format, down} {
			switch f {
			case "", FormatNVFP4, FormatQ8, FormatQ2, FormatQ3:
			default:
				h.Close()
				return nil, fmt.Errorf("experts: layer %d's experts are in %q, not a form the host runs", l, f)
			}
		}
		hl := &hostLayer{format: n.Format, dformat: down, seen: make([]atomic.Int64, E)}
		sz := hl.sizes(sh)
		for i, t := range []struct {
			b    *[]byte
			name string
			n    int
		}{{&hl.gw, n.GateUpBlocks, E * sz[0]}, {&hl.ge, n.GateUpScales, E * sz[1]}, {&hl.dw, n.DownBlocks, E * sz[2]}, {&hl.de, n.DownScales, E * sz[3]}} {
			if *t.b, hl.src[i], hl.nocache[i], err = mapped(t.name, t.n); err != nil {
				h.Close()
				return nil, err
			}
		}
		if hl.gb, err = floats(n.GateUpBias, E*2*I); err == nil {
			hl.db, err = floats(n.DownBias, E*H)
		}
		if err == nil {
			hl.cb, err = floats(n.ChoiceBias, E)
		}
		if err == nil && n.Format == FormatNVFP4 {
			if n.GateUpFactor == "" {
				err = fmt.Errorf("experts: layer %d's NVFP4 gate and up have no factors", l)
			} else {
				hl.gf, err = floats(n.GateUpFactor, E)
			}
		}
		if err == nil && down == FormatNVFP4 {
			if n.DownFactor == "" {
				err = fmt.Errorf("experts: layer %d's NVFP4 down projections have no factors", l)
			} else {
				hl.df, err = floats(n.DownFactor, E)
			}
		}
		if err != nil {
			h.Close()
			return nil, err
		}
		h.layers[l] = hl
	}
	n, first := 0, -1
	for l := range h.layers {
		n = max(n, l+1)
		if first < 0 || l < first {
			first = l
		}
	}
	h.first, h.usage, h.usageTo = first, NewUsage(n, sh.Experts), p.Usage
	h.zeroGate, h.zeroDown = make([]float32, 2*I), make([]float32, H)
	all, budget := h.wiring()
	if v, _ := DebugOpt("wire"); p.Unwired || v == "0" { // BONSAIAI_DEV=moe.wire=0: none wired (for measuring)
		all, budget = false, 0
	}
	h.reads = !all
	switch {
	case all:
		h.prefault(true)
	case budget > 0:
		h.place = newPlacer(h, p, budget, n)
		h.place.start()
	}
	if !all {
		// a router as the checkpoint has it in bf16, mapped: read a row at a time by the guess
		// (float32 copies of Qwen3.6-35B-A3B's 40 routers of 256 x 2048 were 84 MB of heap)
		bf16 := func(name string, want int) []byte {
			f, err := open(name)
			if err != nil {
				return nil
			}
			if t, ok := f.Lookup(name); !ok || t.DType != "BF16" || t.Len() != want {
				return nil
			}
			b, err := f.Map(name)
			if err != nil {
				return nil
			}
			return b
		}
		if routers := hostRouters(rec, sh, floats, bf16); routers != nil {
			h.pre = newPrefetcher(h, routers, prefetchN(sh.TopK))
		}
	}
	if DebugTime() {
		h.times = &runTimes{}
	}
	if path, ok := DebugOpt("trace"); ok && path != "" {
		h.trace = openTrace(path)
	}
	if mr, ok := DebugOpt("min-ratio"); ok && mr != "" {
		if f, err := strconv.ParseFloat(mr, 32); err == nil && f > 0 && f < 1 {
			h.minRatio = float32(f)
		}
	}
	if nc, ok := DebugOpt("nocache"); ok {
		if nc == "0" || nc == "off" || nc == "false" {
			h.noCacheMax = 0
		} else if n, err := strconv.ParseUint(nc, 10, 32); err == nil {
			h.noCacheMax = uint32(n)
		}
	}
	if pf, _ := DebugOpt("prefault"); pf == "wait" { // for measuring: every page in before the first run
		h.warm.Wait()
	}
	return h, nil
}

// ChoiceBias is layer's bias of the choice of its experts (MXFP4.ChoiceBias), nil for none:
// experts.Routing.Choose's bias.
func (h *Host) ChoiceBias(layer int) []float32 {
	if hl := h.layers[layer]; hl != nil {
		return hl.cb
	}
	return nil
}

// prefault touches every page of the experts in the background: the first touch of a page a
// process maps costs a fault, read from the disk or not, and a token's experts are new pages
// until most have been chosen once (gpt-oss-20b on an M3: 9.7 ms a layer for experts first
// touched, 1.1 once touched). The cores that run the experts take it over as they go.
// touched takes the prefault's sums, so that its reads are not compiled away.
var touched atomic.Uint32

// With wire (Host.wire) the pages are wired instead (mlock), so that the system does not drop
// them for others when memory is short: gpt-oss-20b's 10.2 GB of experts on a 16 GB machine with
// a desktop's applications open do not stay in the page cache, and a token's experts are read
// from the disk again (an M3: 4.0 ms a layer for them against 1.1).
func (h *Host) prefault(wire bool) {
	var spans [][]byte
	for _, hl := range h.distinct() {
		spans = append(spans, hl.gw, hl.ge, hl.dw, hl.de)
	}
	h.stop = make(chan struct{})
	n := max(runtime.GOMAXPROCS(0)/2, 1)
	var wired, unwired int64 // under h.mu
	var wireErr error
	for k := range n {
		h.warm.Add(1)
		go func() {
			defer h.warm.Done()
			var sink byte
			for i := k; i < len(spans); i += n {
				b := spans[i]
				if wire {
					err := mlock(b)
					h.mu.Lock()
					if err == nil {
						h.locked = append(h.locked, b)
						wired += int64(len(b))
					} else {
						unwired += int64(len(b))
						wireErr = err
					}
					h.mu.Unlock()
				}
				for j := 0; j < len(b); j += 16 << 10 {
					sink += b[j]
				}
				touched.Add(uint32(sink)) // kept: a sum nobody reads is compiled away
				select {
				case <-h.stop:
					return
				default:
				}
			}
		}()
	}
	debug := DebugTime()
	if debug || wire {
		start := time.Now()
		go func() {
			h.warm.Wait()
			if wire && unwired > 0 {
				// past the system's limit on wired memory (vm.user_wire_limit; the Neural
				// Engine's programs are wired too): the rest stays in the page cache
				fmt.Fprintf(os.Stderr, "experts: wired %.1f of %.1f GB (%v)\n", float64(wired)/1e9, float64(wired+unwired)/1e9, wireErr)
			}
			if debug {
				fmt.Fprintf(os.Stderr, "experts: every page touched in %.1fs\n", time.Since(start).Seconds())
			}
		}()
	}
}

// shardOf is the file of checkpoint that holds tensor name: checkpoint itself, or the one its
// index (model.safetensors.index.json) maps the name to.
func shardOf(checkpoint, name string) (string, error) {
	if filepath.Ext(checkpoint) != ".json" {
		return checkpoint, nil
	}
	raw, err := os.ReadFile(checkpoint)
	if err != nil {
		return "", err
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return "", fmt.Errorf("experts: %s: %w", checkpoint, err)
	}
	f, ok := idx.WeightMap[name]
	if !ok {
		return "", fmt.Errorf("experts: %s has no %s", checkpoint, name)
	}
	return filepath.Join(filepath.Dir(checkpoint), f), nil
}

// fileAt is the checkpoint's file b is mapped from, and b's offset in it.
func (h *Host) fileAt(b []byte) (*safetensors.File, int64, bool) {
	for _, f := range h.files {
		if off, ok := f.MappedAt(b); ok {
			return f, off, true
		}
	}
	return nil, 0, false
}

// Close unmaps the checkpoint.
func (h *Host) Close() {
	if h.debug {
		var in, all int64
		for _, hl := range h.distinct() {
			for _, b := range [][]byte{hl.gw, hl.ge, hl.dw, hl.de} {
				all += int64(len(b))
				n, _ := mem.Resident(b)
				in += n
			}
		}
		line := fmt.Sprintf("experts: %.1f of %.1f GB in memory at the end", float64(in)/1e9, float64(all)/1e9)
		if need := h.dbgNeed.Load(); need > 0 {
			line += fmt.Sprintf("; of the %.1f GB the tokens' experts took, %.1f%% were not in memory when chosen (%.2f GB read for them)",
				float64(need)/1e9, 100*float64(h.dbgMiss.Load())/float64(need), float64(h.dbgMiss.Load())/1e9)
		}
		fmt.Fprintln(os.Stderr, line)
		if in, out := h.dbgIn.Load(), h.dbgOut.Load(); in+out > 0 {
			ms := func(ns, n int64) float64 { return float64(ns) / 1e6 / float64(max(n, 1)) }
			fmt.Fprintf(os.Stderr, "experts: a layer's row with every expert in memory %.2f ms (%d), with some to read %.2f ms (%d, %.2f MB not in memory each); %.2f GB read whole before the runs\n",
				ms(h.dbgInTime.Load(), in), in, ms(h.dbgOutTime.Load(), out), out, float64(h.dbgMiss.Load())/1e6/float64(max(out, 1)), float64(h.dbgRead.Load())/1e9)
		}
	}
	h.trace.close()
	if h.times != nil {
		h.times.report()
		h.times = nil
	}
	if h.pre != nil {
		h.pre.stop()
		h.pre = nil
	}
	if h.npu != nil {
		h.npu.close()
		h.npu = nil
	}
	if h.place != nil {
		h.place.stop()
		h.place = nil
	}
	if h.usage != nil {
		dbg, _ := DebugOpt("usage")
		for _, p := range []string{h.usageTo, dbg} {
			if p == "" {
				continue
			}
			if err := h.usage.AddTo(p); err != nil {
				fmt.Fprintf(os.Stderr, "experts: usage: %v\n", err)
			}
		}
		h.usage = nil
	}
	if h.stop != nil {
		close(h.stop)
		h.warm.Wait()
		h.stop = nil
	}
	for _, b := range h.locked {
		munlock(b)
	}
	h.locked = nil
	for _, f := range h.files {
		f.Close()
	}
	h.files = nil
	for _, f := range h.ncFiles {
		_ = f.Close()
	}
	h.ncFiles = nil
}

// gateBias and downBias are expert e's biases of the gate and up products (2 inter) and of the
// down products (hidden): zeros for experts without them (Qwen3.6's; a slice of zeros for every
// expert of its 40 layers was 126 MB of heap).
func (h *Host) gateBias(hl *hostLayer, e int) []float32 {
	if hl.gb == nil {
		return h.zeroGate
	}
	return hl.gb[e*2*h.shape.Inter : (e+1)*2*h.shape.Inter]
}

func (h *Host) downBias(hl *hostLayer, e int) []float32 {
	if hl.db == nil {
		return h.zeroDown
	}
	return hl.db[e*h.shape.Hidden : (e+1)*h.shape.Hidden]
}

// rowPiece is the weights of a piece of work of runRow: 128 rows of Qwen3.6-35B-A3B's gate and up
// products, 512 of its down products.
const rowPiece = 128 * 2048

// runItems is the most rows of experts (an expert on a row) whose products Run holds at once:
// those of a step of 128 tokens with 8 experts a token (12 MB of Qwen3.6-35B-A3B's).
const runItems = 1024

// oneRow runs a call of one row as runRow; a test sets it false to compare with the rows' form.
var oneRow = true

// rowReady coordinates CPU workers with concurrent expert disk reads in runRow.
type rowReady struct {
	gate, down []atomic.Bool
	waiters    atomic.Int32
	mu         sync.Mutex
	cond       *sync.Cond
}

func newRowReady(k int, gateInit, downInit []bool) *rowReady {
	r := &rowReady{
		gate: make([]atomic.Bool, k),
		down: make([]atomic.Bool, k),
	}
	r.cond = sync.NewCond(&r.mu)
	for i := range k {
		if gateInit[i] {
			r.gate[i].Store(true)
		}
		if downInit[i] {
			r.down[i].Store(true)
		}
	}
	return r
}

func (r *rowReady) notify() {
	if r.waiters.Load() > 0 {
		r.mu.Lock()
		r.cond.Broadcast()
		r.mu.Unlock()
	}
}

func (r *rowReady) wait(canProceed func() bool) {
	r.mu.Lock()
	r.waiters.Add(1)
	for !canProceed() {
		r.cond.Wait()
	}
	r.waiters.Add(-1)
	r.mu.Unlock()
}

// runRow is Run of one row (a generated token), as one piece of work of the cores' workers, woken
// once a layer: as three Runs over all the experts (the rows' form) each wakes them again, and
// after the Neural Engine's part of a step they are asleep (Qwen3.6-35B-A3B's 8 experts of a
// layer took 1.0–1.1 ms with 1.2 ms between the layers against 0.55 back to back).
//
// The cores take the experts' products in pieces of rowPiece weights, any core any piece: first
// those of the gate and up products, and an expert's down products once its activations are
// there (the core that finishes its last piece computes them). With an expert a core, as it was
// first written, a layer waited for its slowest core: on an M3 (4 cores of performance and 4 of
// efficiency) 8 cores were no faster than 4 (0.49 and 0.46 ms back to back, 1.20 and 0.88 with
// 1.2 ms between the layers), a core of efficiency or one that woke late holding a whole expert.
// The values are Run's (the same kernel a row, the experts added in the same order).
// When rr is non-nil, disk reads run concurrently and gate/down pieces become eligible as each
// expert's ranges finish loading.
func (h *Host) runRow(hl *hostLayer, x []float32, idx []int, w []float32, out []float32, cold [][]byte, rr *rowReady) {
	H, I := h.shape.Hidden, h.shape.Inter
	K := len(idx)
	bufs := h.rowBufs.Get()
	if bufs == nil || len(bufs.gu) < K {
		bufs = newRowBufs(K, H, I)
	}
	defer h.rowBufs.Put(bufs)
	xv := bufs.xv
	xv.Quantize(x)
	sz := hl.sizes(h.shape)
	gb, ge, db, de := sz[0], sz[1], sz[2], sz[3]           // an expert's bytes of values and scales, gate and up, down
	rowsG, rowsD := max(rowPiece/H, 1), max(rowPiece/I, 1) // the rows of a piece
	piecesG, piecesD := (2*I+rowsG-1)/rowsG, (H+rowsD-1)/rowsD
	type expert struct {
		gu, down     []float32
		hv           *mxfp4.Vec
		nextG, doneG atomic.Int32
		nextD        atomic.Int32
		ready        atomic.Bool // the activations are there
	}
	ex := make([]expert, K)
	for k := range ex {
		ex[k].gu, ex[k].down, ex[k].hv = bufs.gu[k], bufs.down[k], bufs.hv[k]
	}
	var left atomic.Int32
	left.Store(int32(K * (piecesG + piecesD)))
	gate := func(k, p int) {
		e, x := idx[k], &ex[k]
		var gw, gs []byte
		if cold != nil && cold[k] != nil {
			cb := cold[k]
			gw, gs = cb[:gb], cb[gb:gb+ge]
		} else {
			gw, gs = hl.gw[e*gb:(e+1)*gb], hl.ge[e*ge:(e+1)*ge]
		}
		lo, hi := p*rowsG, min((p+1)*rowsG, 2*I)
		hl.rows(x.gu[lo:hi], gw, gs, e, true, lo, hi, H, xv)
		if hl.gb != nil {
			bias := h.gateBias(hl, e)
			for r := lo; r < hi; r++ {
				x.gu[r] += bias[r]
			}
		}
		if int(x.doneG.Add(1)) < piecesG {
			return
		}
		act := bufs.act[k]
		h.act.apply(act, x.gu)
		x.hv.Quantize(act)
		x.ready.Store(true)
		if rr != nil {
			rr.notify()
		}
	}
	down := func(k, p int) {
		e, x := idx[k], &ex[k]
		var dw, ds []byte
		if cold != nil && cold[k] != nil {
			cb := cold[k]
			dw, ds = cb[gb+ge:gb+ge+db], cb[gb+ge+db:gb+ge+db+de]
		} else {
			dw, ds = hl.dw[e*db:(e+1)*db], hl.de[e*de:(e+1)*de]
		}
		lo, hi := p*rowsD, min((p+1)*rowsD, H)
		hl.rows(x.down[lo:hi], dw, ds, e, false, lo, hi, I, x.hv)
		if hl.db != nil {
			addTo(x.down[lo:hi], h.downBias(hl, e)[lo:hi])
		}
	}
	// a piece of expert k if one is free: of its down products when they can begin
	take := func(k int) bool {
		x := &ex[k]
		if x.ready.Load() && (rr == nil || rr.down[k].Load()) && int(x.nextD.Load()) < piecesD {
			if p := int(x.nextD.Add(1)) - 1; p < piecesD {
				down(k, p)
				if left.Add(-1) == 0 && rr != nil {
					rr.notify()
				}
				return true
			}
		}
		if (rr == nil || rr.gate[k].Load()) && int(x.nextG.Load()) < piecesG {
			if p := int(x.nextG.Add(1)) - 1; p < piecesG {
				gate(k, p)
				if left.Add(-1) == 0 && rr != nil {
					rr.notify()
				}
				return true
			}
		}
		return false
	}
	mxfp4.Parallel(min(K*(piecesG+piecesD), runtime.GOMAXPROCS(0)), func(i int) {
		// each worker from an expert of its own; with none free it checks the others, and if all
		// remaining pieces are waiting on disk reads or activations, waits instead of busy-spinning.
		k := i % K
		missed := 0
		for left.Load() > 0 {
			if take(k) {
				missed = 0
				continue
			}
			k = (k + 1) % K
			missed++
			if missed >= K {
				if rr != nil {
					rr.wait(func() bool {
						if left.Load() == 0 {
							return true
						}
						for j := range K {
							x := &ex[j]
							if (x.ready.Load() && rr.down[j].Load() && int(x.nextD.Load()) < piecesD) ||
								(rr.gate[j].Load() && int(x.nextG.Load()) < piecesG) {
								return true
							}
						}
						return false
					})
				}
				missed = 0
			}
		}
	})
	// added by the experts' numbers, as Run adds them
	order := bufs.order[:K]
	for k := range order {
		order[k] = k
	}
	slices.SortFunc(order, func(a, b int) int { return idx[a] - idx[b] })
	for _, k := range order {
		f32.Axpy(out, w[k], ex[k].down)
	}
}

// rowBufs are runRow's arrays for k experts: the gate and up products, the activations and
// their vector, the down products (with their bias), and the row's vector.
type rowBufs struct {
	xv            *mxfp4.Vec
	gu, act, down [][]float32
	hv            []*mxfp4.Vec
	order         []int
}

func newRowBufs(k, hidden, inter int) *rowBufs {
	b := &rowBufs{xv: mxfp4.NewVec(hidden), order: make([]int, k)}
	for range k {
		b.gu = append(b.gu, make([]float32, 2*inter))
		b.act = append(b.act, make([]float32, inter))
		b.down = append(b.down, make([]float32, hidden))
		b.hv = append(b.hv, mxfp4.NewVec(inter))
	}
	return b
}

// addTo adds b to a (the biases: f32.Axpy by 1 adds exactly).
func addTo(a, b []float32) { f32.Axpy(a, 1, b) }

// apply writes the gated unit of the interleaved gate and up products gu (the gate the even
// values) into dst.
func (a Act) apply(dst, gu []float32) {
	if a.Kind != ActSoftcap {
		alpha, limit, add := a.glu()
		f32.GLU(dst, gu, alpha, limit, add)
		return
	}
	// tanh(z) = 2 sigmoid(2z) - 1, by f32's vector sigmoid: 13 µs an expert of Inkling-2-Mini's
	// in float64 (0.1 ms a layer's 8), 2.5 here
	n := len(dst)
	bp := softcapBufs.Get()
	if bp == nil || len(*bp) < 4*n {
		b := make([]float32, 4*n)
		bp = &b
	}
	defer softcapBufs.Put(bp)
	g, u, t, sg := (*bp)[:n], (*bp)[n:2*n], (*bp)[2*n:3*n], (*bp)[3*n:4*n]
	f32.Deinterleave2(g, u, gu[:2*n])
	f32.Sigmoid(sg, g)
	gc, uc := float32(a.GateCap), float32(a.UpCap)
	for j, x := range g {
		t[j] = x * (2 / gc)
	}
	for j, x := range u {
		u[j] = x * (2 / uc)
	}
	f32.Sigmoid(t, t)
	f32.Sigmoid(u, u)
	for j := range dst {
		dst[j] = gc * (2*t[j] - 1) * sg[j] * uc * (2*u[j] - 1)
	}
}

var softcapBufs syncx.Pool[[]float32]

// glu is the activation's form for f32.GLU: alpha, the limit and what is added to the up.
func (a Act) glu() (alpha, limit, add float32) {
	if a.Kind == ActGptOss {
		return float32(a.Alpha), float32(a.Limit), 1
	}
	return 1, float32(math.Inf(1)), 0
}

// readPiece is the most a read of readIn asks for at once: an SSD's largest requests.
const readPiece = 1 << 20

var readBufs = syncx.Pool[[]byte]{New: func() *[]byte { b := make([]byte, readPiece); return &b }}

// readIn reads the ranges of expert e of layer l that are not all in memory from the file, each
// whole in requests of readPiece, and returns the bytes read. The pages land in the page cache,
// where the mapping finds them. Touching the mapping instead reads them a fault at a time, by
// every core at its own rows: Qwen3.6-35B-A3B on an M3 read 2.2 MB of a layer's experts in 5.9
// ms more than it took with them in memory (0.4 GB/s; the same SSD gives 4.7 GB/s for 1 MiB
// requests, four at a time), and with madvise(WILLNEED) on the ranges first 1.9 MB in 2.6 ms.
// Where what is in memory is not told (mem.Resident), the kernel is asked to read ahead.
func (h *Host) readIn(l, e int) (n int64) {
	hl := h.layers[l]
	now := time.Now().UnixNano()
	if hl == nil || hl.fresh(e, now) {
		return 0
	}
	told := true
	for a := range 4 {
		k, ok := h.readRange(l, e, a)
		n, told = n+k, told && ok
	}
	if told {
		hl.saw(e, h.shape.Experts, now)
	}
	return n
}

// readRange is readIn of one of the expert's four ranges (hostLayer.arrays): the bytes it read,
// and whether the range is in memory now (false where that is not told). Whether it was in
// memory is asked of two of its pages (mem.Probe): a range is read whole and its rows are used
// together, so its pages are there or dropped together, and asking of every page took longer
// than a token's products (2026-11-20, an M3: 47 % of the experts' CPU time against the
// kernel's 19 %).
func (h *Host) enterForeground() {
	h.fgActive.Add(1)
}

func (h *Host) leaveForeground() {
	if h.fgActive.Add(-1) == 0 && h.fgCond != nil {
		h.fgBroadcast()
	}
}

func (h *Host) fgBroadcast() {
	if h.fgCond == nil {
		return
	}
	h.fgMu.Lock()
	h.fgCond.Broadcast()
	h.fgMu.Unlock()
}

func (h *Host) waitForeground(quit <-chan struct{}) bool {
	if h.fgActive.Load() == 0 || h.fgCond == nil {
		return true
	}
	h.fgMu.Lock()
	for h.fgActive.Load() > 0 {
		select {
		case <-quit:
			h.fgMu.Unlock()
			return false
		default:
		}
		h.fgCond.Wait()
	}
	h.fgMu.Unlock()
	return true
}

func readArrayFromFile(src io.ReaderAt, off, length int) (n int64, ok bool) {
	buf := readBufs.Get()
	defer readBufs.Put(buf)
	for pos := 0; pos < length; pos += readPiece {
		k, err := src.ReadAt((*buf)[:min(readPiece, length-pos)], int64(off+pos))
		n += int64(k)
		if err != nil {
			return n, false
		}
	}
	return n, true
}

// readInPrefetch reads expert e of layer l for the background prefetcher, yielding between
// 1 MiB pieces if a foreground read starts or the target layer has already run.
func (h *Host) readInPrefetch(l, e int, quit <-chan struct{}, stale func() bool) (n int64) {
	hl := h.layers[l]
	now := time.Now().UnixNano()
	if hl == nil || hl.fresh(e, now) {
		return 0
	}
	arrs := hl.arrays(h.shape)
	told := true
	buf := readBufs.Get()
	defer readBufs.Put(buf)
	for a := range 4 {
		if stale() || !h.waitForeground(quit) || stale() {
			return n
		}
		arr := arrs[a]
		b := arr.b[e*arr.n : (e+1)*arr.n]
		in, ok := probe(b, 2)
		if !ok {
			willneed(b)
			told = false
			continue
		}
		if in {
			continue
		}
		for pos := 0; pos < len(b); pos += readPiece {
			if pos > 0 && (stale() || !h.waitForeground(quit) || stale()) {
				return n
			}
			k, err := arr.src.ReadAt((*buf)[:min(readPiece, len(b)-pos)], int64(e*arr.n+pos))
			n += int64(k)
			if err != nil {
				told = false
				break
			}
		}
	}
	if told {
		hl.saw(e, h.shape.Experts, now)
	}
	return n
}

func (h *Host) readRange(l, e, array int) (n int64, ok bool) {
	hl := h.layers[l]
	if hl == nil {
		return 0, false
	}
	a := hl.arrays(h.shape)[array]
	b := a.b[e*a.n : (e+1)*a.n]
	in, ok := probe(b, 2)
	if !ok {
		willneed(b)
		return 0, false
	}
	if in {
		return 0, true
	}
	return readArrayFromFile(a.src, e*a.n, a.n)
}

// startSingleRowReads probes the K chosen experts once and launches asynchronous readers (both
// F_NOCACHE cold reads and page-cache reads) so runRow can compute already-resident experts
// immediately and pick up missing experts as soon as their gate/down ranges finish loading.
func (h *Host) startSingleRowReads(key int, hl *hostLayer, idx []int) (cold [][]byte, rr *rowReady, waitReaders func()) {
	if !h.reads {
		return nil, nil, nil
	}
	E := h.shape.Experts
	K := len(idx)
	sz := hl.sizes(h.shape)
	gb, ge, db, de := sz[0], sz[1], sz[2], sz[3]
	total := gb + ge + db + de
	sizes := [4]int{gb, ge, db, de}
	offs := [4]int{0, gb, gb + ge, gb + ge + db}
	arrs := hl.arrays(h.shape)
	now := time.Now().UnixNano()

	var gateBuf, downBuf, pageBuf [16]bool
	var remGBuf, remDBuf [16]atomic.Int32
	var untoldBuf [16]atomic.Bool
	var gateInit, downInit, pageExpert []bool
	var remGate, remDown []atomic.Int32
	var untold []atomic.Bool
	if K <= len(gateBuf) {
		gateInit, downInit, pageExpert = gateBuf[:K], downBuf[:K], pageBuf[:K]
		remGate, remDown, untold = remGBuf[:K], remDBuf[:K], untoldBuf[:K]
	} else {
		gateInit, downInit, pageExpert = make([]bool, K), make([]bool, K), make([]bool, K)
		remGate, remDown, untold = make([]atomic.Int32, K), make([]atomic.Int32, K), make([]atomic.Bool, K)
	}

	type job struct {
		isCold bool
		k, e   int
		a      int // range index for page-cache reads
	}
	var coldJobs, gateJobs, downJobs []job
	useNoCache := h.noCacheMax > 0 && hl.nocache[0] != nil

	for k, e := range idx {
		if (h.place != nil && h.place.on[key*E+e].Load()) || hl.fresh(e, now) {
			gateInit[k], downInit[k] = true, true
			continue
		}
		coldEligible := useNoCache && (h.usage == nil || h.usage.Count(key, e) <= h.noCacheMax)
		var miss [4]bool
		var missG, missD int
		unsupported := false
		// Probe range 0 (gw) first: if missing and eligible for F_NOCACHE, skip probing ranges 1..3.
		b0 := arrs[0].b[e*arrs[0].n : (e+1)*arrs[0].n]
		in0, ok0 := probe(b0, 2)
		if !ok0 {
			willneed(b0)
			unsupported = true
		} else if !in0 {
			miss[0] = true
			missG++
		}
		if coldEligible && !unsupported && miss[0] {
			if cold == nil {
				cold = make([][]byte, K)
			}
			bp := h.coldBufs.Get()
			var buf []byte
			if bp != nil && cap(*bp) >= total {
				buf = (*bp)[:total]
			} else {
				buf = make([]byte, total)
			}
			cold[k] = buf
			coldJobs = append(coldJobs, job{isCold: true, k: k, e: e})
			continue
		}
		for a := 1; a < 4; a++ {
			b := arrs[a].b[e*arrs[a].n : (e+1)*arrs[a].n]
			in, ok := probe(b, 2)
			if !ok {
				willneed(b)
				unsupported = true
			} else if !in {
				miss[a] = true
				if a < 2 {
					missG++
				} else {
					missD++
				}
			}
		}
		if unsupported || (missG == 0 && missD == 0) {
			if !unsupported {
				hl.saw(e, E, now)
			}
			gateInit[k], downInit[k] = true, true
			continue
		}
		if coldEligible {
			if cold == nil {
				cold = make([][]byte, K)
			}
			bp := h.coldBufs.Get()
			var buf []byte
			if bp != nil && cap(*bp) >= total {
				buf = (*bp)[:total]
			} else {
				buf = make([]byte, total)
			}
			cold[k] = buf
			coldJobs = append(coldJobs, job{isCold: true, k: k, e: e})
			continue
		}
		pageExpert[k] = true
		remGate[k].Store(int32(missG))
		remDown[k].Store(int32(missD))
		gateInit[k] = missG == 0
		downInit[k] = missD == 0
		for a := range 2 {
			if miss[a] {
				gateJobs = append(gateJobs, job{k: k, e: e, a: a})
			}
		}
		for a := 2; a < 4; a++ {
			if miss[a] {
				downJobs = append(downJobs, job{k: k, e: e, a: a})
			}
		}
	}

	totalJobs := len(coldJobs) + len(gateJobs) + len(downJobs)
	if totalJobs == 0 {
		return nil, nil, nil
	}
	jobs := make([]job, 0, totalJobs)
	jobs = append(jobs, coldJobs...)
	jobs = append(jobs, gateJobs...)
	jobs = append(jobs, downJobs...)

	h.enterForeground()
	rr = newRowReady(K, gateInit, downInit)
	var next atomic.Int32
	var wg sync.WaitGroup
	nWorkers := min(chosenReaders, totalJobs)
	for range nWorkers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1)) - 1
				if i >= len(jobs) {
					return
				}
				j := jobs[i]
				if j.isCold {
					dst := cold[j.k]
					var readBytes int64
					readPair := func(lo, hi int) {
						for a := lo; a < hi; a++ {
							n, err := hl.nocache[a].ReadAt(dst[offs[a]:offs[a]+sizes[a]], int64(j.e*sizes[a]))
							readBytes += int64(n)
							if (err != nil && err != io.EOF) || n != sizes[a] {
								// Fall back to regular fd into the same scratch slice on partial/error read.
								_, _ = arrs[a].src.ReadAt(dst[offs[a]:offs[a]+sizes[a]], int64(j.e*sizes[a]))
							}
						}
					}
					readPair(0, 2)
					rr.gate[j.k].Store(true)
					rr.notify()
					readPair(2, 4)
					rr.down[j.k].Store(true)
					rr.notify()
					h.dbgRead.Add(readBytes)
					continue
				}
				arr := arrs[j.a]
				n, ok := readArrayFromFile(arr.src, j.e*arr.n, arr.n)
				h.dbgRead.Add(n)
				if !ok {
					untold[j.k].Store(true)
				}
				if j.a < 2 {
					if remGate[j.k].Add(-1) == 0 {
						rr.gate[j.k].Store(true)
						rr.notify()
					}
				} else {
					if remDown[j.k].Add(-1) == 0 {
						rr.down[j.k].Store(true)
						rr.notify()
					}
				}
			}
		}()
	}

	waitReaders = func() {
		wg.Wait()
		h.leaveForeground()
		doneAt := time.Now().UnixNano()
		for k, e := range idx {
			if pageExpert[k] && !untold[k].Load() {
				hl.saw(e, E, doneAt)
			}
		}
	}
	return cold, rr, waitReaders
}

// readers are the reads of readChosen at once.
const chosenReaders = 8

func (h *Host) putColdBufs(cold [][]byte) {
	for _, b := range cold {
		if b != nil {
			buf := b
			h.coldBufs.Put(&buf)
		}
	}
}

// readChosen reads the experts a run chose (the rows of each in byExpert) that are neither wired
// nor in memory, several ranges at once, before the cores run them. Those found there or read
// within residentFor are not asked about.
func (h *Host) readChosen(layer int, byExpert [][]int) {
	E := h.shape.Experts
	hl := h.layers[layer]
	now := time.Now().UnixNano()
	var es []int
	for e, rs := range byExpert {
		if len(rs) > 0 && (h.place == nil || !h.place.on[layer*E+e].Load()) && !hl.fresh(e, now) {
			es = append(es, e)
		}
	}
	if len(es) == 0 {
		return
	}
	var todo [][2]int // expert, range: the blocks first, the longest reads
	for _, a := range []int{0, 2, 1, 3} {
		for _, e := range es {
			todo = append(todo, [2]int{e, a})
		}
	}
	untold := make([]atomic.Bool, E) // an expert with a range of which it could not be told
	one := func(i int) {
		n, ok := h.readRange(layer, todo[i][0], todo[i][1])
		h.dbgRead.Add(n)
		if !ok {
			untold[todo[i][0]].Store(true)
		}
	}
	if len(todo) <= 4*h.shape.TopK {
		// a generated token's: asking is 1 µs a range, less than starting the readers; they
		// read what is not there
		var missing []int
		for i := range todo {
			a := hl.arrays(h.shape)[todo[i][1]]
			e := todo[i][0]
			if in, ok := probe(a.b[e*a.n:(e+1)*a.n], 2); !ok || !in {
				missing = append(missing, i)
			}
		}
		todo2 := make([][2]int, len(missing))
		for j, i := range missing {
			todo2[j] = todo[i]
		}
		todo = todo2
	}
	if len(todo) > 0 {
		var next atomic.Int32
		var wg sync.WaitGroup
		for range min(chosenReaders, len(todo)) {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					i := int(next.Add(1)) - 1
					if i >= len(todo) {
						return
					}
					one(i)
				}
			}()
		}
		wg.Wait()
	}
	for _, e := range es {
		if !untold[e].Load() {
			hl.saw(e, E, now)
		}
	}
}

// distinct are the layers' tensors, each once (the passes of a looped model share theirs).
func (h *Host) distinct() []*hostLayer {
	var out []*hostLayer
	for _, l := range slices.Sorted(maps.Keys(h.layers)) {
		if h.canon[l] == l {
			out = append(out, h.layers[l])
		}
	}
	return out
}

// Has reports whether the host holds layer's experts.
func (h *Host) Has(layer int) bool { return h.layers[layer] != nil }

// Run adds layer's experts' weighted outputs to out (rows of hidden): rows[i]'s experts idx[i]
// weighed by w[i]. The rows that chose an expert run it together: its weights are read once.
func (h *Host) Run(layer int, rows [][]float32, idx [][]int, w [][]float32, out [][]float32) error {
	hl := h.layers[layer]
	if hl == nil {
		return fmt.Errorf("experts: layer %d has no experts held", layer)
	}
	E := h.shape.Experts
	if h.minRatio > 0 {
		trimmedIdx := make([][]int, len(idx))
		trimmedW := make([][]float32, len(w))
		for r := range idx {
			ir, wr := idx[r], w[r]
			if len(wr) <= 1 {
				trimmedIdx[r], trimmedW[r] = ir, wr
				continue
			}
			thr := h.minRatio * wr[0]
			var sum float32
			kept := 0
			for k, wk := range wr {
				if k > 0 && wk < thr {
					break
				}
				sum += wk
				kept++
			}
			if kept == len(wr) {
				trimmedIdx[r], trimmedW[r] = ir, wr
				continue
			}
			nw := make([]float32, kept)
			var origSum float32
			for _, wk := range wr {
				origSum += wk
			}
			scale := float32(1)
			if sum > 0 {
				scale = origSum / sum
			}
			for k := range kept {
				nw[k] = wr[k] * scale
			}
			trimmedIdx[r], trimmedW[r] = ir[:kept], nw
		}
		idx, w = trimmedIdx, trimmedW
	}
	key := h.canon[layer] // the usage and the wiring are of the weights, whatever the pass
	if h.usage != nil {
		h.usage.Add(key, idx)
	}
	h.trace.add(layer, idx)
	if h.place != nil {
		h.place.count(key, idx)
		h.place.ran(layer == h.first)
	}
	if h.debug && len(rows) == 1 {
		var miss int64
		for _, e := range idx[0] {
			for _, b := range h.spans(layer, e) {
				h.dbgNeed.Add(int64(len(b)))
				if in, ok := mem.Resident(b); ok {
					miss += int64(len(b)) - in
				}
			}
		}
		h.dbgMiss.Add(miss)
		start := time.Now()
		defer func() {
			if d := time.Since(start).Nanoseconds(); miss == 0 {
				h.dbgIn.Add(1)
				h.dbgInTime.Add(d)
			} else {
				h.dbgOut.Add(1)
				h.dbgOutTime.Add(d)
			}
		}()
	}
	if h.times != nil && len(rows) == 1 {
		kind, start := h.kind(layer, idx[0]), time.Now()
		defer func() { h.times.add(kind, time.Since(start)) }()
	}
	if h.pre != nil && len(rows) == 1 {
		t := time.Now()
		h.pre.ran(layer, rows[0], idx[0])
		if h.times != nil {
			h.times.guess(time.Since(t))
		}
	}
	if len(rows) == 1 && oneRow {
		if h.npu != nil {
			h.npu.releaseSlots()
		}
		cold, rr, waitReaders := h.startSingleRowReads(key, hl, idx[0])
		if cold != nil {
			defer h.putColdBufs(cold)
		}
		h.runRow(hl, rows[0], idx[0], w[0], out[0], cold, rr)
		if waitReaders != nil {
			waitReaders()
		}
		return nil
	}
	byExpert := make([][]int, E) // the rows that chose each expert, and at which of their k
	byK := make([][]int, E)
	for r := range rows {
		for k, e := range idx[r] {
			byExpert[e] = append(byExpert[e], r)
			byK[e] = append(byK[e], k)
		}
	}
	if h.reads {
		h.readChosen(key, byExpert)
	}
	if h.npu != nil && hl.format == "" && hl.dformat == "" {
		if ok, err := h.tryRunPrefillNPU(hl, rows, byExpert, byK, w, out); err != nil {
			return err
		} else if ok {
			return nil
		}
	}
	var es []int
	for e, rs := range byExpert {
		if len(rs) > 0 {
			es = append(es, e)
		}
	}
	h.runExpertsCPU(hl, es, rows, byExpert, byK, w, out)
	return nil
}

// runExpertsCPU runs the experts in es on rows over the CPU's MXFP4 kernels in bounded groups of
// runItems, adding their weighted outputs to dst.
func (h *Host) runExpertsCPU(hl *hostLayer, es []int, rows [][]float32, byExpert, byK [][]int, w, dst [][]float32) {
	if len(es) == 0 {
		return
	}
	H, I := h.shape.Hidden, h.shape.Inter
	used := make([]bool, len(rows))
	var needRows []int
	for _, e := range es {
		for _, r := range byExpert[e] {
			if !used[r] {
				used[r] = true
				needRows = append(needRows, r)
			}
		}
	}
	xv := make([]*mxfp4.Vec, len(rows))
	mxfp4.Parallel(len(needRows), func(i int) {
		r := needRows[i]
		v := mxfp4.NewVec(H)
		v.Quantize(rows[r])
		xv[r] = v
	})
	type run struct {
		e    int
		gu   [][]float32
		hv   []*mxfp4.Vec
		down [][]float32
	}
	sz := hl.sizes(h.shape)
	gb, ge, db, de := sz[0], sz[1], sz[2], sz[3] // an expert's bytes of values and scales, gate and up, down
	// runJobs is mxfp4.Run of the jobs for MXFP4, mxfp4.RunNV for NVFP4, the jobs' vectors one
	// by one over the cores for Q8 (Job's E is the scales)
	runJobs := func(gate bool, cols int, jobs []mxfp4.Job, es []int) {
		format := hl.format
		if !gate {
			format = hl.dformat
		}
		if format == "" {
			mxfp4.Run(jobs...)
			return
		}
		if format == FormatNVFP4 {
			// by SMMLA as MXFP4's, each expert's factor with its matrix
			for j := range jobs {
				if jobs[j].G = hl.df[es[j]]; gate {
					jobs[j].G = hl.gf[es[j]]
				}
			}
			mxfp4.RunNV(jobs...)
			return
		}
		type item struct{ j, k int }
		var items []item
		for j, jb := range jobs {
			for k := range jb.V {
				items = append(items, item{j, k})
			}
		}
		mxfp4.Parallel(len(items), func(i int) {
			jb := jobs[items[i].j]
			hl.rows(jb.Out[items[i].k], jb.W, jb.E, es[items[i].j], gate, 0, len(jb.Out[items[i].k]), cols, jb.V[items[i].k])
		})
	}
	// the experts in groups of at most runItems rows of theirs, so that the products held at
	// once are those of a step of a prompt however many rows the call has
	group := func(sub []int) {
		var runs []*run
		var jobs []mxfp4.Job
		for _, e := range sub {
			rs := byExpert[e]
			ru := &run{e: e}
			vs := make([]*mxfp4.Vec, len(rs))
			for j, r := range rs {
				ru.gu = append(ru.gu, make([]float32, 2*I))
				vs[j] = xv[r]
			}
			runs = append(runs, ru)
			jobs = append(jobs, mxfp4.Job{Out: ru.gu, W: hl.gw[e*gb : (e+1)*gb], E: hl.ge[e*ge : (e+1)*ge], V: vs})
		}
		runJobs(true, H, jobs, sub)
		jobs = jobs[:0]
		// the activations, a row of an expert each, over the cores
		type item struct {
			ru *run
			j  int
		}
		var items []item
		for _, ru := range runs {
			ru.hv = make([]*mxfp4.Vec, len(ru.gu))
			for j := range ru.gu {
				items = append(items, item{ru, j})
				ru.down = append(ru.down, make([]float32, H))
			}
		}
		mxfp4.Parallel(len(items), func(i int) {
			ru, gu := items[i].ru, items[i].ru.gu[items[i].j]
			if hl.gb != nil {
				addTo(gu, h.gateBias(hl, ru.e))
			}
			act := make([]float32, I)
			h.act.apply(act, gu)
			v := mxfp4.NewVec(I)
			v.Quantize(act)
			ru.hv[items[i].j] = v
		})
		for _, ru := range runs {
			jobs = append(jobs, mxfp4.Job{Out: ru.down, W: hl.dw[ru.e*db : (ru.e+1)*db], E: hl.de[ru.e*de : (ru.e+1)*de], V: ru.hv})
		}
		runJobs(false, I, jobs, sub)
		for _, ru := range runs {
			for j, r := range byExpert[ru.e] {
				y := ru.down[j]
				if hl.db != nil {
					addTo(y, h.downBias(hl, ru.e))
				}
				f32.Axpy(dst[r], w[r][byK[ru.e][j]], y)
			}
		}
	}
	var sub []int
	held := 0
	for _, e := range es {
		rs := byExpert[e]
		if len(rs) == 0 {
			continue
		}
		if held > 0 && held+len(rs) > runItems {
			group(sub)
			sub, held = sub[:0], 0
		}
		sub, held = append(sub, e), held+len(rs)
	}
	if len(sub) > 0 {
		group(sub)
	}
}
