package chain

import (
	"context"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// moe runs the mixture of experts layers of a model cut at them (llm.Routed, the manifest's
// Experts) between the parts: after a part that outputs moe_logits_N, the host picks each row's
// experts from the logits, runs the experts' program on the row (moe_x_N) with the chosen
// experts' arrays bound and writes the result into the next part's input moe_o_N. Every layer's
// experts are held in the program's own input arrays (bonsaiai.Graph.AllocInput), read once from the
// weights file; the chains that Share one load them once.
type moe struct {
	g       *bonsaiai.Graph
	req     *bonsaiai.Request
	shape   experts.Shape
	routing experts.Routing
	x, i, r *bonsaiai.Buffer
	y       *bonsaiai.Buffer
	sArg    int
	guArg   []int
	dnArg   []int
	layers  map[int]*moeLayer
	bufs    []*bonsaiai.Buffer
	locked  [][]byte   // the memory Placement.Reserve wired, unwired by close
	mu      sync.Mutex // one row at a time: the chains that share it run in turn
	// the programs of one expert on all the rows of a call, by its rows (experts.BuildRows)
	rows map[int]*moeRows
	// host runs the experts on the CPU from the checkpoint (llm.HostRouted), in place of g
	host *experts.Host

	// what the experts took, for BONSAIAI_DEV's moe.time: the chain's runs, the rows a layer's experts
	// ran on, their time and the time of the calls alone
	Runs, Calls  int
	Time, Called time.Duration
	// near is how a row's choice goes for experts in memory (experts.Placement.Swap, with
	// BONSAIAI_DEV's moe.swap over it); the rows whose choice ChooseNear made and the experts it
	// swapped
	near           experts.Swap
	Asked, Swapped int
}

// report prints what the experts took with BONSAIAI_DEV's moe.time.
func (m *moe) report() {
	if m == nil || m.Calls == 0 || !experts.DebugTime() {
		return
	}
	ms := func(d time.Duration, n int) float64 { return float64(d.Microseconds()) / 1e3 / float64(n) }
	fmt.Fprintf(os.Stderr, "chain: experts: %d runs, %d layer rows; %.2f ms a layer row (the program's calls %.2f), %.1f ms a run\n",
		m.Runs, m.Calls, ms(m.Time, m.Calls), ms(m.Called, m.Calls), ms(m.Time, max(m.Runs, 1)))
	if m.Asked > 0 {
		fmt.Fprintf(os.Stderr, "chain: experts: %d experts of %d rows' choices went for ones in memory (%.2f a row)\n",
			m.Swapped, m.Asked, float64(m.Swapped)/float64(m.Asked))
	}
}

// moeRows is a loaded program of one expert on the rows of a call.
type moeRows struct {
	g                    *bonsaiai.Graph
	req                  *bonsaiai.Request
	x, i, r, zero        *bonsaiai.Buffer
	ys                   [2]*bonsaiai.Buffer // the calls' outputs in turn, each the next call's acc
	sArg, gu, dn, acc, y int
}

// minRows is the fewest valid rows a call's experts run on with the program of all its rows
// rather than a row at a time: the rows' choices cover most of a layer's experts, each read once,
// where a row at a time reads its k.
const minRows = 3

type moeLayer struct {
	gu, dn []*bonsaiai.Buffer
	scales *bonsaiai.Buffer
	bias   []float32
}

// loadMoE loads the experts' program and every layer's experts.
func loadMoE(ctx context.Context, c *Chain, rec *llm.ExpertsRecord, p experts.Placement) (*moe, error) {
	if rec.Host != nil {
		h, err := experts.OpenHostWith(rec.Host, rec.Shape, p)
		if err != nil {
			return nil, fmt.Errorf("chain: the experts: %w", err)
		}
		if c.dev != nil && c.dev.Info().Backend == "coreai" && c.units == "" {
			h.EnablePrefillNPU(c.gr, c.units)
		}
		if experts.DebugTime() {
			fmt.Fprintf(os.Stderr, "chain: the experts of %d layers on the CPU, from %s\n", len(rec.Host.Layers), rec.Host.Checkpoint)
		}
		return &moe{shape: rec.Shape, routing: rec.Routing, host: h, near: nearOf(p.Swap)}, nil
	}
	g, err := c.gr.Compile(ctx, bonsaiai.GraphSource{Path: rec.Program.Path, Units: c.units})
	if err != nil {
		return nil, fmt.Errorf("chain: the experts' program: %w", err)
	}
	m := &moe{g: g, shape: rec.Shape, routing: rec.Routing, layers: map[int]*moeLayer{}}
	if m.req, err = g.NewRequest(); err != nil {
		m.close()
		return nil, err
	}
	arg := func(name string) (bonsaiai.ArgInfo, error) {
		a, ok := g.Arg(name)
		if !ok {
			return a, fmt.Errorf("chain: the experts' program has no %s", name)
		}
		return a, nil
	}
	own := func(name string) (*bonsaiai.Buffer, error) {
		a, err := arg(name)
		if err != nil {
			return nil, err
		}
		var b *bonsaiai.Buffer
		if a.Kind == bonsaiai.ArgOutput {
			b, err = g.AllocOutput(a.Index)
		} else {
			b, err = g.AllocInput(a.Index)
		}
		if err != nil {
			return nil, err
		}
		m.bufs = append(m.bufs, b)
		return b, m.req.Bind(a.Index, b)
	}
	for _, p := range []struct {
		b    **bonsaiai.Buffer
		name string
	}{{&m.x, "x"}, {&m.i, "i"}, {&m.r, "r"}, {&m.y, "y"}} {
		if *p.b, err = own(p.name); err != nil {
			m.close()
			return nil, err
		}
	}
	a, err := arg("S")
	if err != nil {
		m.close()
		return nil, err
	}
	m.sArg = a.Index
	for k := 0; k < rec.Shape.TopK; k++ {
		gu, err := arg(fmt.Sprintf("gu%d", k))
		if err != nil {
			m.close()
			return nil, err
		}
		dn, err := arg(fmt.Sprintf("dn%d", k))
		if err != nil {
			m.close()
			return nil, err
		}
		m.guArg, m.dnArg = append(m.guArg, gu.Index), append(m.dnArg, dn.Index)
	}
	m.rows = map[int]*moeRows{}
	for _, rr := range rec.Rows {
		mr, err := loadRows(ctx, c, rr.Path)
		if err != nil {
			m.close()
			return nil, err
		}
		m.rows[mr.ys[0].Size()/(2*rec.Shape.Hidden)] = mr
		m.bufs = append(m.bufs, mr.x, mr.i, mr.r, mr.zero, mr.ys[0], mr.ys[1])
	}
	f, err := safetensors.Open(rec.Weights)
	if err != nil {
		m.close()
		return nil, err
	}
	defer f.Close()
	read := func(b *bonsaiai.Buffer, name string) error {
		sec, t, err := f.Section(name)
		if err != nil {
			return err
		}
		if int(sec.Size()) != b.Size() {
			return fmt.Errorf("chain: the experts' %s has %d bytes, the program takes %d (%v)", name, sec.Size(), b.Size(), t.Shape)
		}
		_, err = io.ReadFull(sec, b.Bytes())
		return err
	}
	alloc := func(index int) (*bonsaiai.Buffer, error) {
		b, err := g.AllocInput(index)
		if err == nil {
			m.bufs = append(m.bufs, b)
		}
		return b, err
	}
	// Placement.Reserve wires the experts' arrays into memory (mlock), in turn up to it: short of
	// memory, the system compresses or swaps out the experts no row chose for a while, and a
	// prompt's calls then wait for them. LFM2-8B-A1B on a 16 GB M2 (2026-11-27, 2352 tokens of
	// prompt and 300 generated): 17.0 s and 12.8 tokens/s none wired, 16.2 s and 13.3 all (7.23
	// GiB); with another process holding 6 GB, 19.2 s and 6.1 tokens/s against 17.9 s and 11.6.
	// None by default: the arrays wired stay so while the model is loaded, idle too, which takes
	// the memory from the other applications (the Neural Engine wires those it runs anyway).
	budget := p.Reserve
	wire := budget > 0
	var wired int64
	var wireErr error
	if wire {
		read0 := read
		read = func(b *bonsaiai.Buffer, name string) error {
			if err := read0(b, name); err != nil {
				return err
			}
			if wireErr == nil && wired+int64(b.Size()) <= budget {
				if wireErr = mlock(b.Bytes()); wireErr == nil {
					wired += int64(b.Size())
					m.locked = append(m.locked, b.Bytes())
				}
			}
			return nil
		}
	}
	for _, l := range rec.Layers {
		ml := &moeLayer{}
		for e := 0; e < rec.Shape.Experts; e++ {
			gu, err := alloc(m.guArg[0])
			if err == nil {
				err = read(gu, experts.GateUpName(l, e))
			}
			if err != nil {
				m.close()
				return nil, err
			}
			dn, err := alloc(m.dnArg[0])
			if err == nil {
				err = read(dn, experts.DownName(l, e))
			}
			if err != nil {
				m.close()
				return nil, err
			}
			ml.gu, ml.dn = append(ml.gu, gu), append(ml.dn, dn)
		}
		if ml.scales, err = alloc(m.sArg); err == nil {
			err = read(ml.scales, experts.ScalesName(l))
		}
		if err != nil {
			m.close()
			return nil, err
		}
		if rec.Routing.Bias {
			if ml.bias, err = f.Float32(experts.BiasName(l)); err != nil {
				m.close()
				return nil, err
			}
		}
		m.layers[l] = ml
	}
	if wireErr != nil {
		fmt.Fprintf(os.Stderr, "chain: %.2f GiB of the experts wired (the memory reserved for them), the rest not: %v\n", float64(wired)/(1<<30), wireErr)
	}
	if experts.DebugTime() {
		fmt.Fprintf(os.Stderr, "chain: the experts of %d layers held (%.2f GiB wired), placement %v\n", len(rec.Layers), float64(wired)/(1<<30), g.Placement())
	}
	return m, nil
}

// loadRows loads a program of one expert on a call's rows (experts.BuildRows).
func loadRows(ctx context.Context, c *Chain, path string) (*moeRows, error) {
	g, err := c.gr.Compile(ctx, bonsaiai.GraphSource{Path: path, Units: c.units})
	if err != nil {
		return nil, fmt.Errorf("chain: the experts' program of rows: %w", err)
	}
	mr := &moeRows{g: g}
	if mr.req, err = g.NewRequest(); err != nil {
		g.Close()
		return nil, err
	}
	idx := map[string]int{}
	for _, n := range []string{"x", "i", "S", "gu", "dn", "r", "acc", "y"} {
		a, ok := g.Arg(n)
		if !ok {
			mr.req.Close()
			g.Close()
			return nil, fmt.Errorf("chain: %s has no %s", path, n)
		}
		idx[n] = a.Index
	}
	mr.sArg, mr.gu, mr.dn, mr.acc, mr.y = idx["S"], idx["gu"], idx["dn"], idx["acc"], idx["y"]
	in := func(n string) (*bonsaiai.Buffer, error) {
		b, err := g.AllocInput(idx[n])
		if err == nil {
			err = mr.req.Bind(idx[n], b)
		}
		return b, err
	}
	fail := func(err error) (*moeRows, error) {
		for _, b := range []*bonsaiai.Buffer{mr.x, mr.i, mr.r, mr.zero, mr.ys[0], mr.ys[1]} {
			if b != nil {
				b.Close()
			}
		}
		mr.req.Close()
		g.Close()
		return nil, err
	}
	if mr.x, err = in("x"); err != nil {
		return fail(err)
	}
	if mr.i, err = in("i"); err != nil {
		return fail(err)
	}
	if mr.r, err = in("r"); err != nil {
		return fail(err)
	}
	if mr.zero, err = in("acc"); err != nil { // zeros: the first expert's acc
		return fail(err)
	}
	for j := range mr.ys {
		if mr.ys[j], err = g.AllocOutput(mr.y); err != nil {
			return fail(err)
		}
	}
	return mr, nil
}

func (m *moe) close() {
	if m == nil {
		return
	}
	if m.host != nil {
		m.host.Close()
		m.host = nil
	}
	for _, mr := range m.rows {
		mr.req.Close()
		mr.g.Close()
	}
	m.rows = nil
	for _, b := range m.locked {
		munlock(b)
	}
	m.locked = nil
	if m.req != nil {
		m.req.Close()
	}
	for _, b := range m.bufs {
		b.Close()
	}
	if m.g != nil {
		m.g.Close()
	}
	m.bufs = nil
}

// run runs layer's experts on the first rows of xs (fp16, rows of hidden) from the router's
// logits (fp16, rows of experts), writing their output into out (fp16, as xs); the other rows of
// out are zeros (padding past the step's tokens, which the host does not keep).
func (m *moe) run(ctx context.Context, layer int, xs, logits, out []byte, rows int) error {
	if m.host != nil {
		return m.runHost(layer, xs, logits, out, rows)
	}
	ml := m.layers[layer]
	if ml == nil {
		return fmt.Errorf("chain: layer %d has no experts held", layer)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	start := time.Now()
	H, E, K := m.shape.Hidden, m.shape.Experts, m.shape.TopK
	if mr := m.rows[len(xs)/(2*H)]; mr != nil && rows >= minRows {
		err := m.runRows(ctx, mr, ml, xs, logits, out, rows)
		m.Calls += rows
		m.Time += time.Since(start)
		return err
	}
	clear(out)
	lg := make([]float32, E)
	idx := make([]int, K)
	w := make([]float32, K)
	fi := make([]float32, K)
	if err := m.req.Bind(m.sArg, ml.scales); err != nil {
		return err
	}
	for row := 0; row < rows; row++ {
		vecops.F16ToF32(lg, logits[2*row*E:2*(row+1)*E])
		m.routing.Choose(lg, ml.bias, idx, w)
		for k, e := range idx {
			if err := m.req.Bind(m.guArg[k], ml.gu[e]); err != nil {
				return err
			}
			if err := m.req.Bind(m.dnArg[k], ml.dn[e]); err != nil {
				return err
			}
			fi[k] = float32(e)
		}
		vecops.F32ToF16(m.i.Bytes(), fi)
		vecops.F32ToF16(m.r.Bytes(), w)
		copy(m.x.Bytes(), xs[2*row*H:2*(row+1)*H])
		for _, b := range []*bonsaiai.Buffer{m.x, m.i, m.r} {
			b.SyncToDevice(0, b.Size())
		}
		t0 := time.Now()
		if err := m.req.Run(ctx); err != nil {
			return fmt.Errorf("chain: layer %d's experts: %w", layer, err)
		}
		m.Called += time.Since(t0)
		m.y.SyncFromDevice(0, m.y.Size())
		copy(out[2*row*H:2*(row+1)*H], m.y.Bytes())
	}
	m.Calls += rows
	m.Time += time.Since(start)
	return nil
}

// moeHooks finds the parts after which the host runs a layer's experts: those that output
// moe_logits_N, by part index.
func (t *tier) moeHooks() (map[*Part]int, error) {
	hooks := map[*Part]int{}
	for i, p := range t.parts {
		for _, name := range p.outNames() {
			if strings.HasPrefix(name, "moe_logits_") {
				var layer int
				if _, err := fmt.Sscanf(name, "moe_logits_%d", &layer); err != nil {
					return nil, fmt.Errorf("chain: part %d: output %s", i, name)
				}
				for _, n := range []string{fmt.Sprintf("moe_x_%d", layer), fmt.Sprintf("moe_o_%d", layer)} {
					if t.outputs[n] == nil && t.inputs[n] == nil {
						return nil, fmt.Errorf("chain: part %d outputs %s but no part has %s", i, name, n)
					}
				}
				hooks[p] = layer
			}
		}
	}
	return hooks, nil
}

// runExperts runs the experts of layer after its part: the step's rows are those up to the one
// the input last picks (the program that reads prompts), else all.
func (t *tier) runExperts(ctx context.Context, layer int) error {
	xs, lg := t.outputs[fmt.Sprintf("moe_x_%d", layer)], t.outputs[fmt.Sprintf("moe_logits_%d", layer)]
	o := t.inputs[fmt.Sprintf("moe_o_%d", layer)]
	xs.SyncFromDevice(0, xs.Size())
	lg.SyncFromDevice(0, lg.Size())
	if err := t.moe.run(ctx, layer, xs.Bytes(), lg.Bytes(), o.Bytes(), t.stepRows(layer)); err != nil {
		return err
	}
	return o.SyncToDevice(0, o.Size())
}

// stepRows is the rows of the step in the tier's inputs that layer's experts run on: those up to
// the one the input last picks (the program that reads prompts), else all.
func (t *tier) stepRows(layer int) int {
	rows := t.outShape[fmt.Sprintf("moe_x_%d", layer)][1]
	// the valid rows: those step_valid marks (a program of several tokens checking drafts: a
	// call without a draft runs its experts on its one row, and last may pick a row before the
	// step's last, decode.Program.RunTail), else up to the one last marks
	in := t.inputs["step_valid"]
	if in == nil {
		in = t.inputs["last"]
	}
	if in != nil {
		b := in.Bytes()
		n := 0
		for j := 0; 2*j+1 < len(b); j++ {
			if b[2*j] != 0 || b[2*j+1] != 0 {
				n = j + 1
			}
		}
		if n > 0 && n <= rows {
			rows = n
		}
	}
	return rows
}

// hostRows is the most rows one call of the host's experts takes of several steps' (runMany) on
// the CPU alone: with 8 of 256 experts a row, 512 rows give an expert 16, two full groups of the
// kernel that takes 8 vectors at a time (Qwen3.6-35B-A3B on an M3: 0.139 ms a row at 128 rows a
// call, 0.089 at 512, 0.085 at 1024). When the Neural Engine takes hot prefill experts
// (HasPrefillNPU), prefillHostRows gathers up to 2048 rows of a wave so each active expert's
// weights are unpacked to fp16 once across 64 rows per call.
const (
	hostRows        = 512
	prefillHostRows = 2048
)

// runMany runs layer's experts for several steps: xs and logits are each step's moe_x_N and
// moe_logits_N and rows its rows, and out, of each step's moe_o_N, is written. On the host the
// steps' rows go together, hostRows a call: an expert is decoded once for all the rows of a call
// that chose it, and a step of 128 tokens gives most of 256 experts fewer rows than the kernel
// takes at a time. The values differ from a step at a time in the last bits (which kernel takes a
// row depends on how many rows share its expert, and they sum in different orders).
func (m *moe) runMany(ctx context.Context, layer int, xs, logits, out [][]byte, rows []int) error {
	if m.host == nil {
		for c := range xs {
			if err := m.run(ctx, layer, xs[c], logits[c], out[c], rows[c]); err != nil {
				return err
			}
		}
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	start := time.Now()
	H, E := m.shape.Hidden, m.shape.Experts
	type at struct{ step, row int }
	var from []at
	var x, y [][]float32
	var idx [][]int
	var w [][]float32
	lg := make([]float32, E)
	flush := func() error {
		if len(from) == 0 {
			return nil
		}
		if err := m.host.Run(layer, x, idx, w, y); err != nil {
			return fmt.Errorf("chain: layer %d's experts: %w", layer, err)
		}
		for i, a := range from {
			vecops.F32ToF16(out[a.step][2*a.row*H:2*(a.row+1)*H], y[i])
		}
		m.Calls += len(from)
		from, x, y, idx, w = from[:0], x[:0], y[:0], idx[:0], w[:0]
		return nil
	}
	maxBatch := hostRows
	if m.host.HasPrefillNPU() {
		maxBatch = prefillHostRows
	}
	for c := range xs {
		clear(out[c])
		for r := range rows[c] {
			xr, yr, ir, wr := m.decodeHostRow(layer, xs[c], logits[c], r, rows[c], lg, m.host.ChoiceBias(layer))
			from, x, y, idx, w = append(from, at{c, r}), append(x, xr), append(y, yr), append(idx, ir), append(w, wr)
			if len(from) == maxBatch {
				if err := flush(); err != nil {
					return err
				}
			}
		}
	}
	if err := flush(); err != nil {
		return err
	}
	m.Time += time.Since(start)
	m.Called += time.Since(start)
	return nil
}

// runRows runs a call's experts with the program of all its rows: each expert any of the first
// rows chose once, the rows' weights for it (0 for the others) in r, the outputs summed through
// acc.
func (m *moe) runRows(ctx context.Context, mr *moeRows, ml *moeLayer, xs, logits, out []byte, rows int) error {
	H, E, K := m.shape.Hidden, m.shape.Experts, m.shape.TopK
	R := len(xs) / (2 * H)
	lg := make([]float32, E)
	idx := make([]int, K)
	w := make([]float32, K)
	weights := make([][]float32, E) // by expert, a weight a row; nil for an expert no row chose
	for row := 0; row < rows; row++ {
		vecops.F16ToF32(lg, logits[2*row*E:2*(row+1)*E])
		m.routing.Choose(lg, ml.bias, idx, w)
		for k, e := range idx {
			if weights[e] == nil {
				weights[e] = make([]float32, R)
			}
			weights[e][row] = w[k]
		}
	}
	copy(mr.x.Bytes(), xs)
	mr.x.SyncToDevice(0, mr.x.Size())
	if err := mr.req.Bind(mr.sArg, ml.scales); err != nil {
		return err
	}
	acc := mr.zero
	n := 0
	for e, we := range weights {
		if we == nil {
			continue
		}
		y := mr.ys[n%2]
		for _, b := range []struct {
			i int
			b *bonsaiai.Buffer
		}{{mr.gu, ml.gu[e]}, {mr.dn, ml.dn[e]}, {mr.acc, acc}, {mr.y, y}} {
			if err := mr.req.Bind(b.i, b.b); err != nil {
				return err
			}
		}
		vecops.F32ToF16(mr.i.Bytes(), []float32{float32(e)})
		vecops.F32ToF16(mr.r.Bytes(), we)
		mr.i.SyncToDevice(0, mr.i.Size())
		mr.r.SyncToDevice(0, mr.r.Size())
		t0 := time.Now()
		if err := mr.req.Run(ctx); err != nil {
			return fmt.Errorf("chain: an expert of %d rows: %w", R, err)
		}
		m.Called += time.Since(t0)
		y.SyncFromDevice(0, y.Size())
		acc = y
		n++
	}
	copy(out, acc.Bytes())
	return nil
}

// nearOf is s (models.yaml's experts_swap) with BONSAIAI_DEV's moe.swap=N (how many of a row's
// lowest chosen experts may go for one in memory, 0: none), moe.swap-look=N (of how many after
// the chosen), moe.swap-margin=F (how much lower the other's key may be) and moe.swap-rows=N (in
// calls of at most this many rows) over it: Routing.ChooseNear with Host.Resident.
func nearOf(s experts.Swap) experts.Swap {
	if v, ok := experts.DebugOpt("swap"); ok {
		s.Experts, _ = strconv.Atoi(v)
	}
	if v, ok := experts.DebugOpt("swap-look"); ok {
		s.Look, _ = strconv.Atoi(v)
	}
	if v, ok := experts.DebugOpt("swap-rows"); ok {
		s.Rows, _ = strconv.Atoi(v)
	}
	if v, ok := experts.DebugOpt("swap-margin"); ok {
		s.Margin, _ = strconv.ParseFloat(v, 64)
	}
	s = s.Defaults()
	if s.Experts > 0 && experts.DebugTime() {
		fmt.Fprintf(os.Stderr, "chain: experts: up to %d of a row's chosen go for one in memory of the next %d within %.3g (calls of up to %d rows)\n",
			s.Experts, s.Look, s.Margin, s.Rows)
	}
	return s
}

// decodeHostRow unpacks row r (of a call of rows) of layer's hidden input and router logits from
// fp16 and selects its top-k experts: some of them near in memory with BONSAIAI_DEV's moe.swap.
func (m *moe) decodeHostRow(layer int, xs, logits []byte, r, rows int, lg, bias []float32) (xr, yr []float32, ir []int, wr []float32) {
	H, E, K := m.shape.Hidden, m.shape.Experts, m.shape.TopK
	xr, yr = make([]float32, H), make([]float32, H)
	vecops.F16ToF32(xr, xs[2*r*H:2*(r+1)*H])
	vecops.F16ToF32(lg, logits[2*r*E:2*(r+1)*E])
	ir, wr = make([]int, K), make([]float32, K)
	if n := m.near; n.Experts > 0 && rows <= n.Rows {
		m.Swapped += m.routing.ChooseNear(lg, bias, ir, wr, func(e int) bool { return m.host.Resident(layer, e) },
			n.Experts, n.Look, float32(n.Margin))
		m.Asked++
		return xr, yr, ir, wr
	}
	m.routing.Choose(lg, bias, ir, wr)
	return xr, yr, ir, wr
}

// runHost runs layer's experts on the CPU (llm.HostRouted).
func (m *moe) runHost(layer int, xs, logits, out []byte, rows int) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	start := time.Now()
	H, E := m.shape.Hidden, m.shape.Experts
	x := make([][]float32, rows)
	idx := make([][]int, rows)
	w := make([][]float32, rows)
	y := make([][]float32, rows)
	lg := make([]float32, E)
	for r := range rows {
		x[r], y[r], idx[r], w[r] = m.decodeHostRow(layer, xs, logits, r, rows, lg, m.host.ChoiceBias(layer))
	}
	if err := m.host.Run(layer, x, idx, w, y); err != nil {
		return fmt.Errorf("chain: layer %d's experts: %w", layer, err)
	}
	clear(out)
	for r := range rows {
		vecops.F32ToF16(out[2*r*H:2*(r+1)*H], y[r])
	}
	m.Calls += rows
	m.Time += time.Since(start)
	m.Called += time.Since(start)
	return nil
}
