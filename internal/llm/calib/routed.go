package calib

import (
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/paged"
	"github.com/shibukawa/bonsaiai/internal/mem"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// MeasureRouted is Measure for a mixture of experts model (llm.Routed) whose experts the host
// runs on its CPU from host (experts.HostRecord, the conversion's MXFP4 file: llm.ConvertRoutedGraph):
// a program of the whole model cannot be built (its parts end where the experts begin), so the
// parts PlanRouted cuts at the experts, their caches inside (not split at the attention), run on
// the CPU in turn with the experts between them, as one program to the session. ctxRows computes
// the inputs of a model that takes rows from the tokens before (llm.ContextInputs: Qwen4's n-gram
// embedding) after each token's embedding; nil for another.
func MeasureRouted(ctx context.Context, model llm.Model, w llm.Weights, opts llm.Options, host *experts.HostRecord, ctxRows llm.ContextRows, seqs [][]int32, margin float64, log io.Writer) (*Ranges, error) {
	if margin < 1 {
		return nil, fmt.Errorf("calib: a margin of %v (1 or more)", margin)
	}
	rm, ok := model.(llm.Routed)
	if !ok {
		return nil, fmt.Errorf("calib: the model has no mixture of experts layers")
	}
	const q = 64
	longest := 0
	for _, s := range seqs {
		longest = max(longest, len(s))
	}
	amax := map[string]float32{}
	rms := map[string]float32{}
	trace := func(_, name string, m, r float32) {
		amax[name] = max(amax[name], m)
		rms[name] = max(rms[name], r)
	}
	whole, lins, done, err := routedCPU(model, w, opts, host, q, (longest+q-1)/q*q+q, trace)
	if err != nil {
		return nil, err
	}
	defer done()
	start := time.Now()
	for _, ids := range seqs {
		s, err := decode.New(whole, rm)
		if err != nil {
			return nil, err
		}
		for i := 0; i < len(ids); i += q {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			var rows [][]float32
			for j := i; j < min(i+q, len(ids)); j++ {
				r, err := llm.TokenRow(w, model, ids[j])
				if err != nil {
					return nil, err
				}
				if ctxRows != nil {
					r = ctxRows.Row(r, ids[:j+1])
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
			continue // an input of a part: not traced
		}
		if in == 0 || out == 0 || isBad(in) || isBad(out) {
			return nil, fmt.Errorf("calib: %s: ranges %v and %v", l.weight, in, out)
		}
		m := float32(margin)
		r.Linears[l.weight] = Linear{In: Round(in * m), Out: Round(out * m), InRMS: Round(rms[l.x])}
	}
	if log != nil {
		fmt.Fprintf(log, "calibrated %d of %d linears' ranges on the CPU over %d texts (its parts, the experts between them) in %v\n", len(r.Linears), len(lins), len(seqs), time.Since(start).Round(time.Second))
	}
	return r, nil
}

// routedCPU is the program over the parts of a mixture of experts model on the CPU (opts' formats
// and q tokens a call, a cache of cache tokens), with its experts from host between them (trace
// each part's operations' magnitudes, nil for none), as MeasureRouted runs it; with its parts'
// linears (their activations' names prefixed by the part's index), and what closes it.
func routedCPU(model llm.Model, w llm.Weights, opts llm.Options, host *experts.HostRecord, q, cache int, trace func(op, name string, m, r float32)) (decode.Program, []linear, func(), error) {
	chunk := pagedChunk(model, cache)
	rm, ok := model.(llm.Routed)
	if !ok {
		return decode.Program{}, nil, nil, fmt.Errorf("calib: the model has no mixture of experts layers")
	}
	o := opts
	o.Seq, o.Cache, o.Paged, o.LastRow, o.KVOnly, o.Hidden, o.HeadRows = q, cache, chunk, false, false, false, nil
	o.Backend = ""
	plan, err := llm.PlanRouted(model, o, math.MaxInt64)
	if err != nil {
		return decode.Program{}, nil, nil, err
	}
	// the experts placed as a run places them by the memory (wired when they fit): unwired, on
	// Windows (no mem.Probe there) the calibration of Qwen4-35B-A3B read its 17 GB of experts a
	// page fault at a time over and over, about 250 MB/s for more than an hour (2026-12-08)
	h, err := experts.OpenHostWith(host, rm.ExpertShape(), experts.Placement{})
	if err != nil {
		return decode.Program{}, nil, nil, err
	}
	dir, err := os.MkdirTemp("", "bonsaiai-calib")
	if err != nil {
		h.Close()
		return decode.Program{}, nil, nil, err
	}
	// the parts, and the session's program over them: x the first part's, y the last's, the
	// other inputs and outputs (the caches, the positions) shared by name
	type part struct {
		p      *program
		layer  int // the layer whose experts follow it, -1 for none
		moeIn  int // the layer whose experts' output it takes, -1 for none
		closer io.Closer
		// passed are its inputs that an earlier part outputs (Qwen4's streams, hc_res_N and
		// hc_inj_N), by the index of that part
		passed map[string]int
	}
	var parts []part
	closeAll := func() {
		for _, pt := range parts {
			pt.closer.Close()
		}
		h.Close()
		os.RemoveAll(dir)
	}
	fail := func(err error) (decode.Program, []linear, func(), error) {
		closeAll()
		return decode.Program{}, nil, nil, err
	}
	// every part held open keeps its weights as float32 after its first run: with more of them
	// than a quarter of the memory, each part is opened for its run alone (cpuProgramReopened)
	pre, layerBytes, post := llm.EstimateBytes(model, o)
	weights := pre + post
	for _, b := range layerBytes {
		weights += b
	}
	lean := Reopen || leanFloats(o.Format)*weights > mem.Physical()/4 && mem.Physical() > 0
	var lins []linear
	whole := decode.Program{In: map[string][]byte{}, Out: map[string][]byte{}, InShape: map[string][]int{}, OutShape: map[string][]int{}}
	for i, pp := range plan {
		path := filepath.Join(dir, fmt.Sprintf("p%d.mlpackage", i))
		po := o
		po.Start, po.Layers = pp.Start, pp.Layers
		if _, err := llm.WritePart(path, model, w, po, nil); err != nil {
			return fail(err)
		}
		var p *program
		var f io.Closer = noClose{}
		if lean {
			p, err = cpuProgramReopened(path)
		} else {
			var prog *milcpu.Program
			if prog, f, err = milcpu.OpenPackage(path); err == nil {
				if p, err = cpuProgram(path, prog); err != nil {
					f.Close()
				}
			}
		}
		if err != nil {
			return fail(err)
		}
		l, err := linears(path)
		if err != nil {
			f.Close()
			return fail(err)
		}
		for k := range l { // each part's MIL names are its own: the part's index keeps them apart
			l[k].x, l[k].y = fmt.Sprintf("%d/%s", i, l[k].x), fmt.Sprintf("%d/%s", i, l[k].y)
		}
		lins = append(lins, l...)
		pt := part{p: p, layer: -1, moeIn: -1, closer: f}
		for name := range p.OutShape {
			if n, ok := strings.CutPrefix(name, "moe_logits_"); ok {
				fmt.Sscan(n, &pt.layer)
			}
		}
		for name := range p.InShape {
			if n, ok := strings.CutPrefix(name, "moe_o_"); ok {
				fmt.Sscan(n, &pt.moeIn)
			}
		}
		pt.passed = map[string]int{}
		for name := range p.InShape {
			if name == "x" || strings.HasPrefix(name, "moe_o_") || llm.CacheInput(name) {
				continue
			}
			for j := len(parts) - 1; j >= 0; j-- {
				if _, ok := parts[j].p.OutShape[name]; ok {
					pt.passed[name] = j
					break
				}
			}
		}
		for name, sh := range p.InShape {
			if name == "x" && i > 0 || strings.HasPrefix(name, "moe_o_") {
				continue
			}
			if _, ok := pt.passed[name]; ok {
				continue
			}
			if b, ok := whole.In[name]; ok && len(b) == len(p.In[name]) {
				p.In[name] = b // one buffer for the inputs every part takes
				continue
			}
			whole.In[name], whole.InShape[name] = p.In[name], sh
		}
		parts = append(parts, pt)
	}
	taken := map[string]bool{}
	for _, pt := range parts {
		for name := range pt.passed {
			taken[name] = true
		}
	}
	for i, pt := range parts {
		for name, sh := range pt.p.OutShape {
			if name == "y" && i < len(parts)-1 || strings.HasPrefix(name, "moe_") || taken[name] {
				continue
			}
			whole.Out[name], whole.OutShape[name] = pt.p.Out[name], sh
		}
	}
	sh := rm.ExpertShape()
	H, E, K := sh.Hidden, sh.Experts, sh.TopK
	routing := rm.Routing()
	runExperts := func(layer int, xs, logits, out []byte) error {
		rows := len(xs) / (2 * H)
		x, y, idx, wt := make([][]float32, rows), make([][]float32, rows), make([][]int, rows), make([][]float32, rows)
		lg := make([]float32, E)
		for r := range rows {
			x[r], y[r], idx[r], wt[r] = make([]float32, H), make([]float32, H), make([]int, K), make([]float32, K)
			vecops.F16ToF32(x[r], xs[2*r*H:2*(r+1)*H])
			vecops.F16ToF32(lg, logits[2*r*E:2*(r+1)*E])
			routing.Choose(lg, h.ChoiceBias(layer), idx[r], wt[r])
		}
		if err := h.Run(layer, x, idx, wt, y); err != nil {
			return err
		}
		for r := range rows {
			vecops.F32ToF16(out[2*r*H:2*(r+1)*H], y[r])
		}
		return nil
	}
	runParts := func(lo, hi int) error {
		for i := lo; i < hi; i++ {
			pt := parts[i]
			if i > 0 {
				copy(pt.p.In["x"], parts[i-1].p.Out["y"])
			}
			for name, j := range pt.passed {
				copy(pt.p.In[name], parts[j].p.Out[name])
			}
			if pt.moeIn >= 0 {
				prev := parts[i-1].p
				n := fmt.Sprint(pt.moeIn)
				if err := runExperts(pt.moeIn, prev.Out["moe_x_"+n], prev.Out["moe_logits_"+n], pt.p.In["moe_o_"+n]); err != nil {
					return err
				}
			}
			var mo milcpu.Options
			if trace != nil {
				prefix := fmt.Sprintf("%d/", i)
				mo.Trace = func(op, name string, m, r float32) { trace(op, prefix+name, m, r) }
			}
			if err := pt.p.Run(mo); err != nil {
				return fmt.Errorf("calib: part %d: %w", i, err)
			}
		}
		return nil
	}
	if chunk == 0 {
		whole.Run = func() error { return runParts(0, len(parts)) }
		return whole, lins, closeAll, nil
	}
	// split at the attention: a stage ends with the part that outputs a layer's queries, and the
	// session attends over its cache between stages with the attention program on the CPU
	var stages [][2]int
	lo := 0
	for i, pt := range parts {
		for name := range pt.p.OutShape {
			if n, ok := strings.CutPrefix(name, "attn_q_"); ok {
				var layer int
				fmt.Sscan(n, &layer)
				whole.Attend = append(whole.Attend, layer)
				stages = append(stages, [2]int{lo, i + 1})
				lo = i + 1
			}
		}
	}
	stages = append(stages, [2]int{lo, len(parts)})
	whole.RunPart = func(i int) error { return runParts(stages[i][0], stages[i][1]) }
	pm := model.(llm.Paged)
	apath := filepath.Join(dir, "attn.mlpackage")
	if _, _, err := paged.Write(apath, pm.PagedShape(), "grouped", q, chunk, ""); err != nil {
		return fail(err)
	}
	aprog, af, err := milcpu.OpenPackage(apath)
	if err != nil {
		return fail(err)
	}
	closeAttn := closeAll
	closeAll = func() { af.Close(); closeAttn() }
	ap, err := cpuProgram(apath, aprog)
	if err != nil {
		return fail(err)
	}
	whole.Attn = &decode.Attention{
		Chunk: chunk,
		Q:     ap.In["q"], O: ap.Out["o"], M: ap.Out["m"], L: ap.Out["l"],
		NewBuf: func(n int) (decode.Buf, error) { return heapBuf(make([]byte, n)), nil },
		Run: func(k, v, mask decode.Buf) error {
			copy(ap.In["k"], k.Bytes())
			copy(ap.In["v"], v.Bytes())
			copy(ap.In["mask"], mask.Bytes())
			return ap.Run(milcpu.Options{})
		},
	}
	whole.Context = cache
	return whole, lins, closeAll, nil
}

// heapBuf is a chunk of the cache in Go's heap (decode.Buf), for the attention on the CPU.
type heapBuf []byte

func (b heapBuf) Bytes() []byte { return b }
func (heapBuf) Close() error    { return nil }

// pagedChunk is the chunk of the attention a calibration on the CPU attends over a model split
// at its attention in (calibPaged), which holds the cache of cache tokens: 0 for a model whose
// parts take their caches inside (not split).
func pagedChunk(model llm.Model, cache int) int {
	if _, ok := model.(llm.Windowed); !ok {
		return 0
	}
	c := 512
	for c < cache {
		c *= 2
	}
	return c
}

// RoutedCPU is a mixture of experts model on the CPU's float32 (routedCPU, a token a call over a
// cache of cache tokens): a reference for its programs on an NPU with the same experts.
func RoutedCPU(model llm.Model, w llm.Weights, opts llm.Options, host *experts.HostRecord, cache int) (decode.Program, func(), error) {
	p, _, done, err := routedCPU(model, w, opts, host, 1, cache, nil)
	return p, done, err
}

// Reopen has every part opened for each of its runs whatever the memory (a test's: the runs
// give the same values either way).
var Reopen bool

// noClose closes nothing: a part opened for each run has nothing held between them.
type noClose struct{}

func (noClose) Close() error { return nil }

// leanFloats is how many times a program's weights in format take as the interpreter's float32:
// 2 for fp16, 4 for 8 bits, 8 for 4 bits (and for a format not known, the most).
func leanFloats(format string) int64 {
	switch {
	case format == "fp16":
		return 2
	case strings.HasSuffix(format, "8"):
		return 4
	}
	return 8
}
