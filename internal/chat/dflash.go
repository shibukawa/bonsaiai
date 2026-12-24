package chat

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	bonsaiai "github.com/shibukawa/bonsaiai"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/chain"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/dflash2"
	g4arch "github.com/shibukawa/bonsaiai/internal/llm/gemma4"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3dflash"
)

// A block drafter guesses a block of drafts in one call from the target's features (its layers'
// hidden states, which the target's programs output: the Arch param taps), for the target to
// check in one call of its program of as many tokens (docs/design/llm-decoding.md, block
// drafters). Two networks: a DFlash2 drafter (internal/llm/dflash2, Gemma 4 E2B's) and
// Lottolabs' for LFM3-1.7B (internal/llm/lfm3dflash). A model's recipe names its drafter
// (apple.convert's drafter, dflashbuild.go); its export holds the program, the drafter's
// config.json (drafterConfigFile), the rows of the target's output layer the program has
// (draft-vocab.json) and a DFlash2 drafter's candidate selector (selectorFile). Core AI only.

// drafterConfigFile is the drafter's config.json in its export.
const drafterConfigFile = "drafter.json"

// selectorFile is a DFlash2 drafter's candidate selector (its two codebooks, bf16) in its export.
const selectorFile = "selector.safetensors"

// dflashSpec is a block drafter's config: one of its networks'.
type dflashSpec struct {
	d2 *dflash2.Config    // a DFlash2 drafter (config.json's dflash_config or speculators_config)
	l3 *lfm3dflash.Config // Lottolabs' drafter for LFM3 (config.json's taps)
	a4 *g4arch.Assistant  // Gemma 4's MTP assistant (model_type gemma4_assistant, assist.go)
}

// loadDFlashConfig reads a drafter's config.json at path.
func loadDFlashConfig(path string) (*dflashSpec, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("chat: the block drafter's config: %w", err)
	}
	return parseDFlashConfig(raw)
}

// parseDFlashConfig parses a drafter's config.json: a DFlash2 drafter's (sglang's dflash_config,
// vLLM speculators' speculators_config, Liquid AI's lfm3_dflash2_draft) or Lottolabs' (taps).
func parseDFlashConfig(raw []byte) (*dflashSpec, error) {
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(raw, &keys); err != nil {
		return nil, fmt.Errorf("chat: the block drafter's config.json: %w", err)
	}
	s := &dflashSpec{}
	var err error
	switch {
	case keys["dflash_config"] != nil || keys["speculators_config"] != nil || dflash2.IsLiquid(keys["model_type"]):
		s.d2, err = dflash2.ParseConfig(raw)
	case keys["taps"] != nil:
		s.l3, err = lfm3dflash.ParseConfig(raw)
	case isModelType(keys["model_type"], "gemma4_assistant"):
		s.a4, err = g4arch.ParseAssistant(raw)
	default:
		err = fmt.Errorf("chat: the block drafter's config.json is of no drafter bonsaiai knows (dflash_config, speculators_config, model_type lfm3_dflash2_draft or gemma4_assistant, or taps)")
	}
	if err != nil {
		return nil, err
	}
	return s, nil
}

func (s *dflashSpec) arch() *llm.Arch {
	if s.l3 != nil {
		return lfm3dflash.Arch
	}
	if s.a4 != nil {
		return g4arch.AssistantArch
	}
	return dflash2.Arch
}

func (s *dflashSpec) model() llm.Cached {
	if s.l3 != nil {
		return s.l3
	}
	if s.a4 != nil {
		return s.a4
	}
	return s.d2
}

func (s *dflashSpec) block() int {
	if s.l3 != nil {
		return s.l3.Block()
	}
	return s.d2.Block()
}

func (s *dflashSpec) features() int {
	if s.l3 != nil {
		return s.l3.Features()
	}
	return s.d2.Features()
}

func (s *dflashSpec) hidden() int { return s.model().Hidden() }

func (s *dflashSpec) layers() int { return s.model().Layers() }

func (s *dflashSpec) headDim() int {
	if s.l3 != nil {
		return s.l3.HeadDim
	}
	return s.d2.HeadDim
}

// taps are the target layers whose features the drafter reads, as the target's Arch param taps
// counts them.
func (s *dflashSpec) taps() []int {
	if s.l3 != nil {
		return s.l3.TargetLayers
	}
	if s.a4 != nil {
		return nil // the target's h and keys and values (hidden-out), no features
	}
	return s.d2.DFlash.TargetLayers
}

// tapsParam is taps as the Arch param taps writes them.
func (s *dflashSpec) tapsParam() string {
	var ks []string
	for _, k := range s.taps() {
		ks = append(ks, strconv.Itoa(k))
	}
	return strings.Join(ks, ",")
}

// ring is the drafter's ring of the context's keys and values: its window (2048), at least a
// block.
func (s *dflashSpec) ring() int {
	if s.l3 != nil {
		return max(s.l3.Window(), s.l3.Block())
	}
	if s.a4 != nil {
		return assistCache
	}
	return max(s.d2.Window(), s.d2.Block())
}

// hasParam reports whether the architecture has the param name.
func hasParam(a *llm.Arch, name string) bool {
	for _, p := range a.Params {
		if p.Name == name {
			return true
		}
	}
	return false
}

// dflashDrafter runs the drafter for an Engine. The context is the target's features of the
// sequence fed (fed), a row a position from base: the ring holds the keys and values of those
// before pending, and pending are the rows still to add. A call adds up to a block of pending
// rows; the last also drafts the block after them. Positions count from base: the drafter's
// attention, with RoPE, sees relative positions only, so it can start anywhere the target's
// features are known.
type dflashDrafter struct {
	e    *Engine
	s    *dflashSpec
	ch   *chain.Chain
	p    decode.Program
	sel  *dflash2.Selector // a DFlash2 drafter's candidate selector
	ids  []int32           // the tokens of the program's logits
	ring int
	mask []float32   // a DFlash2 drafter's mask token's embedding
	fed  []int32     // the tokens whose features are context (written or pending)
	base int         // fed's position of the first entry
	pos  int         // the entries written into the ring
	pend [][]float32 // the rows not written yet
	last []float32   // the features of the last row written (a call of none repeats it)
	fail bool
	gate *dflashGate
	// whether the last drafts were the drafter's, the time it took for them, and the drafts and
	// the prompt's lookup had at that chance (what the gate weighs the drafter against)
	lastBlock  bool
	lastTime   time.Duration
	lastDrafts []int32
	lastLook   []int32
	catchUp    time.Duration // the calls of the last guess that only caught the context up
	lastCtx    int           // the context's rows the last block read
	stats      dflashStats
	dump       string // BONSAIAI_DEV=dflash.dump: a directory for each call's inputs and outputs
	hist       []byte // with dump: the features of fed, fp16
}

// dflashStats are the drafter's calls and their time: in all (Time), and its program's runs
// alone (Run; the rest is the host's: inputs, the ring, the logits' best).
type dflashStats struct {
	Calls, Blocks int
	Time, Run     time.Duration
	// the drafting chances the prompt's lookup took: on a match of dflashLookupMatch tokens or
	// more (Lookup), while the gate held the drafter back (Held)
	Lookup, Held int
}

// loadDFlash opens the drafter whose program (in its export, convertDrafter) is prog for e.
func loadDFlash(ctx context.Context, e *Engine, prog string) (*dflashDrafter, error) {
	dir := filepath.Dir(prog)
	s, err := loadDFlashConfig(filepath.Join(dir, drafterConfigFile))
	if err != nil {
		return nil, err
	}
	d := &dflashDrafter{e: e, s: s, ring: s.ring(), dump: devenv.Value("dflash.dump"), gate: newDFlashGate()}
	if d.ids, err = readDraftVocab(prog); err != nil {
		return nil, err
	}
	if s.d2 != nil {
		if d.sel, err = dflash2.OpenSelector(filepath.Join(dir, selectorFile), s.d2); err != nil {
			return nil, err
		}
	}
	if d.ch, err = chain.Open(ctx, e.dev, prog); err != nil {
		d.close()
		return nil, err
	}
	if !d.ch.OnNPU() {
		e.logf("the DFlash drafter's program is NOT all on the NPU")
	}
	d.p = d.ch.Program(context.WithoutCancel(ctx))
	rows := s.block() // x: the block's embeddings (DFlash2), the anchor's (Lottolabs')
	if s.l3 != nil {
		rows = 1
	}
	if v := d.p.InShape["x"]; len(v) != 3 || v[1] != rows || v[2] != s.hidden() {
		d.close()
		return nil, fmt.Errorf("chat: the DFlash drafter's program takes x %v, not (1, %d, %d)", v, rows, s.hidden())
	}
	if v := d.p.OutShape["y"]; len(v) != 3 || v[1] != s.block()-1 || (d.ids != nil && v[2] != len(d.ids)) {
		d.close()
		return nil, fmt.Errorf("chat: the DFlash drafter's program gives y %v for %d tokens", v, len(d.ids))
	}
	if s.d2 != nil {
		row, err := e.tokenRow(int32(s.d2.DFlash.MaskToken))
		if err != nil {
			d.close()
			return nil, err
		}
		d.mask = row[:s.hidden()]
	}
	return d, nil
}

func (d *dflashDrafter) close() {
	if d.ch != nil {
		d.ch.Close()
		d.ch = nil
	}
	if d.sel != nil {
		d.sel.Close()
		d.sel = nil
	}
}

// reset empties the context: the next rows recorded start it at their position.
func (d *dflashDrafter) reset(at int) {
	d.fed, d.base, d.pos, d.pend, d.last = d.fed[:0], at, 0, nil, nil
}

// record takes the target's features of the tokens fed[pos0:], which a call just kept; none
// (a step that does not give them) leaves a gap the context cannot cross: it starts again after.
func (d *dflashDrafter) record(fed []int32, pos0 int, taps [][]float32) {
	if d.fail {
		return
	}
	// how much of the context is still of fed's beginning, up to pos0
	n := 0
	for n < len(d.fed) && d.base+n < pos0 && fed[d.base+n] == d.fed[n] {
		n++
	}
	switch {
	case d.base+n != pos0 || d.base > pos0:
		// a gap before pos0, or the context starts after it: start anew at pos0
		d.reset(pos0)
	case n < d.pos && d.pos > d.ring:
		// written rows no longer of the sequence, in a ring that went round: start anew
		d.reset(pos0)
	case n < len(d.fed):
		// back to n: the slots of the rows after it are masked as positions before the
		// first (StepInputs), as the ring has not gone round
		d.fed = d.fed[:n]
		if n < d.pos {
			d.pos, d.pend, d.last = n, nil, nil
		} else {
			d.pend = d.pend[:n-d.pos]
		}
	}
	// (a program with some of the features alone, Gemma 4's that writes the caches, gives none)
	if len(taps) != len(fed)-pos0 || len(taps) > 0 && len(taps[0]) != d.s.features() {
		d.reset(len(fed))
		return
	}
	d.fed = append(d.fed, fed[pos0:]...)
	d.pend = append(d.pend, taps...)
	if d.dump != "" {
		d.dumpFeatures(taps)
	}
}

// draft guesses up to k tokens after seq (the tokens fed and the one just picked): the prompt's
// lookup when it matches dflashLookupMatch tokens or more, or while the gate holds the drafter
// back; else the drafter's block.
func (d *dflashDrafter) draft(seq []int32, k int) []int32 {
	d.lastBlock = false
	look, match := lookupDraft(seq, k)
	switch {
	case d.fail || k <= 0:
		return look
	case len(look) > 0 && match >= dflashLookupMatch:
		d.stats.Lookup++
		return look
	case !d.gate.allow():
		d.stats.Held++
		return look
	}
	last := len(seq) - 1
	if d.base+len(d.fed) != last || len(d.fed) == 0 || (len(d.pend) == 0 && d.last == nil) {
		return look // the context does not reach the anchor
	}
	if n := dflashCatchUp(); len(d.pend) > n {
		d.keepLast(n)
	}
	t0 := time.Now()
	d.catchUp = 0
	drafts, err := d.guess(seq[last])
	if err != nil {
		d.fail = true
		d.e.logf("the block drafter is off: %v", err)
		return look
	}
	drafts = drafts[:min(k, len(drafts))]
	// (the gate weighs what a block costs: the catching up once after a pause or a long prompt
	// is not every block's)
	d.lastBlock, d.lastTime, d.lastDrafts, d.lastLook, d.lastCtx = true, time.Since(t0)-d.catchUp, drafts, look, d.pos
	return drafts
}

// resetRequest starts the gate anew for a request: what pays depends on what is asked.
func (d *dflashDrafter) resetRequest() {
	d.gate = newDFlashGate()
	d.lastBlock = false
}

// observed tells the drafter what the check of its last drafts kept (accepted of them, then the
// token picked) and took. The prompt's lookup at that chance would have advanced as far as its
// drafts agree with those tokens (at least: past them the tokens are not known).
func (d *dflashDrafter) observed(accepted int, picked int32, took time.Duration) {
	if !d.lastBlock {
		return
	}
	d.lastBlock = false
	got := append(slices.Clone(d.lastDrafts[:min(accepted, len(d.lastDrafts))]), picked)
	look := 0
	for look < len(d.lastLook) && look < len(got) && d.lastLook[look] == got[look] {
		look++
	}
	if d.lastCtx >= dflashGateContext {
		d.gate.checked(accepted+1, 1+look, d.lastTime, took)
	}
}

// keepLast drops the pending rows but the last n: the context starts again at the first kept
// (its ring empty), so that a long prompt or a pause does not cost the drafter a call for every
// block of rows before them.
func (d *dflashDrafter) keepLast(n int) {
	cut := len(d.pend) - n
	at := d.base + d.pos + cut
	fed, rows := slices.Clone(d.fed[d.pos+cut:]), d.pend[cut:]
	d.reset(at)
	d.fed, d.pend = append(d.fed, fed...), rows
}

// guess adds the pending rows to the context and drafts the block after anchor.
func (d *dflashDrafter) guess(anchor int32) ([]int32, error) {
	b, w := d.s.block(), d.s.hidden()
	t0 := time.Now()
	defer func() { d.stats.Time += time.Since(t0) }()
	x, err := d.e.tokenRow(anchor)
	if err != nil {
		return nil, err
	}
	if d.s.d2 != nil {
		// the anchor, then the mask token
		xs := make([]float32, b*w)
		copy(xs, x[:w])
		for i := 1; i < b; i++ {
			copy(xs[i*w:], d.mask)
		}
		bonsaiai.EncodeF16(d.p.In["x"], xs)
	} else {
		bonsaiai.EncodeF16(d.p.In["x"], x[:w])
	}
	for {
		n := min(len(d.pend), b)
		final := len(d.pend) <= b // the call that drafts; those before catch the context up
		tc := time.Now()
		if err := d.call(n); err != nil {
			return nil, err
		}
		if !final {
			d.catchUp += time.Since(tc)
		}
		if len(d.pend) == 0 {
			break
		}
	}
	d.stats.Blocks++
	v := d.p.OutShape["y"][2]
	logits := make([]float32, (b-1)*v)
	bonsaiai.DecodeF16(logits, d.p.Out["y"])
	var drafts []int32
	var cands [][]int32
	var unary, projs [][]float32
	if d.s.d2 != nil {
		// the rows' candidates, the top_k of each row's logits, and the selector's best path
		r := d.s.d2.DFlash.SelectorRank
		proj := make([]float32, (b-1)*r)
		bonsaiai.DecodeF16(proj, d.p.Out["sel"])
		cands, unary, projs = make([][]int32, b-1), make([][]float32, b-1), make([][]float32, b-1)
		for e := range b - 1 {
			idx, vals := dflash2.TopK(logits[e*v:(e+1)*v], d.sel.TopK)
			d.vocabIDs(idx)
			cands[e], unary[e], projs[e] = idx, vals, proj[e*r:(e+1)*r]
		}
		drafts = d.sel.Walk(anchor, cands, unary, projs)
	} else {
		// each row's best (drafter.py: the argmax of each row)
		cands, unary = make([][]int32, b-1), make([][]float32, b-1)
		for e := range b - 1 {
			idx, vals := dflash2.TopK(logits[e*v:(e+1)*v], dflashDumpTop)
			d.vocabIDs(idx)
			cands[e], unary[e] = idx, vals
			drafts = append(drafts, idx[0])
		}
	}
	if d.dump != "" {
		d.writeDump(anchor, cands, unary, projs, drafts, logits)
	}
	return drafts, nil
}

// vocabIDs turns indices of the program's logits into the tokens they are of.
func (d *dflashDrafter) vocabIDs(idx []int32) {
	if d.ids == nil {
		return
	}
	for i, j := range idx {
		idx[i] = d.ids[j]
	}
}

// call runs the program once, adding the first n pending rows to the context (written into the
// ring after it).
func (d *dflashDrafter) call(n int) error {
	b, f := d.s.block(), d.s.features()
	// the rows after the n are padding, masked: real rows (a norm of zeros, its epsilon an fp16
	// zero, is NaN, which the mask does not take away). With none, the last row written again
	// (Lottolabs' drafter reads ctx's row of the anchor's position-1, StepInputs' last; it is
	// not written twice)
	rows := d.pend[:n]
	if n == 0 && d.last != nil {
		rows = [][]float32{d.last}
	}
	if len(rows) > 0 {
		ctx := make([]float32, b*f)
		for i := range b {
			copy(ctx[i*f:], rows[i%len(rows)])
		}
		bonsaiai.EncodeF16(d.p.In["ctx"], ctx)
	}
	for name, v := range d.s.model().StepInputs(d.pos, n, b, d.ring) {
		in, ok := d.p.In[name]
		if !ok {
			return fmt.Errorf("the drafter's program takes no %s", name)
		}
		bonsaiai.EncodeF16(in, v)
	}
	t0 := time.Now()
	if err := d.p.Run(); err != nil {
		return err
	}
	d.stats.Run += time.Since(t0)
	d.stats.Calls++
	hd := d.s.headDim()
	for l := range d.s.layers() {
		for _, kv := range []string{"k", "v"} {
			name := fmt.Sprintf("kv_%s_%d", kv, l)
			ring, nw := d.p.In[name], d.p.Out[name+"_new"]
			heads := d.p.InShape[name][1]
			for r := range n {
				slot := (d.pos + r) % d.ring
				for h := range heads {
					copy(ring[2*(h*d.ring+slot)*hd:2*(h*d.ring+slot+1)*hd], nw[2*(h*b+r)*hd:2*(h*b+r+1)*hd])
				}
			}
		}
	}
	if n > 0 {
		d.last = d.pend[n-1]
	}
	d.pos += n
	d.pend = d.pend[n:]
	return nil
}

// dumpFeatures appends the context's rows to the dump's features of the context from base
// (feats-BASE.f16, fp16 rows of the features' width), for tools/ref/ref_dflash2.py.
func (d *dflashDrafter) dumpFeatures(taps [][]float32) {
	w := 2 * d.s.features()
	d.hist = d.hist[:min(len(d.hist), (len(d.fed)-len(taps))*w)]
	for _, r := range taps {
		b := make([]byte, w)
		bonsaiai.EncodeF16(b, r)
		d.hist = append(d.hist, b...)
	}
}

// dflashDumpEvery is how often a block is dumped (its features are the context's, megabytes).
const dflashDumpEvery = 4

// dflashDumpTop is the candidates of each row a dump of Lottolabs' drafter has.
const dflashDumpTop = 8

// writeDump writes a block's inputs and outputs for tools/ref/ref_dflash2.py and
// tools/ref/ref_lfm3dflash.py: the context's features (block-N.f16, fp16 rows of its pos
// positions from base), the anchor after them; the candidates of each draft row with their
// logits (unary), a DFlash2 drafter's projections of the rows (proj), and the drafts; for
// Lottolabs' drafter, also the rows' logits over the draft vocabulary (block-N.y.f16).
func (d *dflashDrafter) writeDump(anchor int32, cands [][]int32, unary, proj [][]float32, drafts []int32, logits []float32) {
	if d.stats.Blocks%dflashDumpEvery != 1 || len(d.hist) < d.pos*2*d.s.features() {
		return
	}
	if err := os.MkdirAll(d.dump, 0o755); err != nil {
		return
	}
	name := filepath.Join(d.dump, fmt.Sprintf("block-%05d", d.stats.Blocks))
	rec := map[string]any{"base": d.base, "pos": d.pos, "anchor": anchor, "fed": d.fed[:d.pos], "candidates": cands,
		"unary": unary, "drafts": drafts}
	if proj != nil {
		rec["proj"] = proj
	}
	b, _ := json.Marshal(rec)
	os.WriteFile(name+".f16", d.hist[:d.pos*2*d.s.features()], 0o644)
	os.WriteFile(name+".json", b, 0o644)
	if d.s.l3 != nil {
		y := make([]byte, 2*len(logits))
		bonsaiai.EncodeF16(y, logits)
		os.WriteFile(name+".y.f16", y, 0o644)
	}
}

// isModelType reports whether a config.json's model_type (JSON) is t.
func isModelType(v json.RawMessage, t string) bool {
	var got string
	return json.Unmarshal(v, &got) == nil && got == t
}
