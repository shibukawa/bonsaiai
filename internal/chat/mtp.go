package chat

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/chain"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
)

// mtpDrafter guesses drafts with a checkpoint's multi-token prediction layer (Config.MTP,
// internal/llm/qwen35's MTP): at position t it reads the model's final hidden state h_t and the
// embedding of token t+1 and guesses token t+2. Its decoder layer attends over an entry for each
// position it has read, in a KV cache of its own, so it reads every position the model does:
// after each call of the model, the positions whose next token is now known, and the last one with
// the token just picked, whose logits give the first draft. It guesses further from its own final
// hidden state in place of the model's, one token per call, and then goes back to the positions
// read for real (decode.Session.Truncate: the cache is its only state).
//
// Its positions start at base: the layer's attention, with RoPE, sees relative positions only,
// so it can start anywhere the model's hidden states are known, without the sequence before.
type mtpDrafter struct {
	e      *Engine
	chains []*chain.Chain
	sess   *decode.Session
	k      int // the most drafts it guesses in a row
	// ids are the tokens of the layer's logits, in order, when they are of a part of the
	// vocabulary (draftVocab); nil: all of it
	ids []int32
	// scan, when non-nil, scores the MTP layer's hidden state h on CPU over the full vocabulary
	// (0% OOV) when the MTP program was exported without lm_head (Options.Hidden).
	scan *DraftScan

	// fed is the sequence the hidden states and the entries are of; hrows the model's final
	// hidden states at positions [hbase, hbase+len(hrows)) of it
	fed   []int32
	hbase int
	hrows [][]float32
	// base is the position of the session's first entry, and real the entries read for real
	// (the session's position after Truncate); -1: the session is empty and starts anywhere
	base, real int
	failed     bool // an error turned it off
	// start is the most positions the layer reads before its first draft when it starts anew
	// (0: mtpStart; routedMTPStart of a layer with experts of its own), and answerOnly that it
	// does not read the prompt's positions (the same layer): the prompt is then read as without
	// it, a stage at a time, not a step at a time for its hidden states (Engine.prefill)
	start      int
	answerOnly bool
	// of a model built rotated (Config.Rotated), whose layer is not: unrot takes the
	// embeddings and the hidden states back to the checkpoint's, and final (1 + w of the final
	// norm, which the rotated programs leave out of h) scales the hidden states after
	unrot func([]float32)
	final []float32

	guard      mtpGuard // skips MTP temporarily on high OOV or sustained very low acceptance
	lastDraftN int      // MTP drafts proposed on the latest draft() call (0 if skipped or lookup won)
}

// mtpGuard suppresses wasted MTP calls without reducing the normal draft depth (d=2 is fastest on
// fixed-batch ANE verification): it skips MTP when recent tokens are mostly outside draftVocab
// (>25% OOV over the last 32 tokens) or when rolling acceptance over 8 MTP steps drops below 15%,
// backing off for 8..16 steps before probing again.
type mtpGuard struct {
	inVocab  []bool
	hist     [8]struct{ drafted, accepted int }
	nHist    int
	pos      int
	skipLeft int
	cooldown int
	probing  bool
}

func (g *mtpGuard) setVocab(ids []int32) {
	if len(ids) == 0 {
		g.inVocab = nil
		return
	}
	var hi int32
	for _, id := range ids {
		if id > hi {
			hi = id
		}
	}
	if hi < 0 || hi > 1<<22 {
		g.inVocab = nil
		return
	}
	g.inVocab = make([]bool, hi+1)
	for _, id := range ids {
		if id >= 0 {
			g.inVocab[id] = true
		}
	}
}

func (g *mtpGuard) reset() {
	g.nHist, g.pos = 0, 0
	g.skipLeft, g.cooldown = 0, 0
	g.probing = false
}

func (g *mtpGuard) allow(seq []int32) bool {
	if len(g.inVocab) > 0 && len(seq) >= 16 {
		win := seq
		if len(win) > 32 {
			win = win[len(win)-32:]
		}
		oov, checked := 0, 0
		for _, id := range win {
			if id < 0 {
				continue
			}
			checked++
			if int(id) >= len(g.inVocab) || !g.inVocab[id] {
				oov++
			}
		}
		if checked >= 16 && oov*4 > checked {
			return false
		}
	}
	if g.skipLeft > 0 {
		g.skipLeft--
		return false
	}
	return true
}

func (g *mtpGuard) observe(drafted, accepted int) {
	if drafted <= 0 {
		return
	}
	if g.probing {
		g.probing = false
		if accepted > 0 {
			g.nHist, g.pos = 0, 0
			g.cooldown = 0
			return
		}
		g.cooldown = min(max(g.cooldown*2, 8), 16)
		g.skipLeft = g.cooldown
		g.probing = true
		return
	}
	g.hist[g.pos] = struct{ drafted, accepted int }{drafted, accepted}
	g.pos = (g.pos + 1) % len(g.hist)
	if g.nHist < len(g.hist) {
		g.nHist++
	}
	if g.nHist < len(g.hist) {
		return
	}
	totD, totA := 0, 0
	for _, h := range g.hist {
		totD += h.drafted
		totA += h.accepted
	}
	if totD > 0 && totA*100 < totD*15 {
		g.nHist, g.pos = 0, 0
		g.cooldown = 8
		g.skipLeft = g.cooldown
		g.probing = true
	}
}

func (m *mtpDrafter) resetRequest() {
	m.guard.reset()
	m.lastDraftN = 0
}

func (m *mtpDrafter) observed(accepted int) {
	if m.lastDraftN > 0 {
		m.guard.observe(m.lastDraftN, accepted)
		m.lastDraftN = 0
	}
}

// embed is the row of token t the layer's program takes as x, in a slice of one as Engine.rows
// gives it. A model whose rows end with inputs computed from the tokens before (Qwen4's n-gram
// rows, llm.ContextInputs) gives the layer the token's embedding alone: its program has no such
// input, and those rows are read from a table on the disk.
func (m *mtpDrafter) embed(t int32) ([][]float32, error) {
	if m.e.ctxRows == nil || t < 0 {
		return m.e.rows([]int32{t})
	}
	v, err := m.e.tokenRow(t)
	if err != nil {
		return nil, err
	}
	return [][]float32{v[:min(len(v), m.e.model.Hidden())]}, nil
}

// plain is row taken back from the rotated residual (unrot) and, for a hidden state, scaled by
// the final norm's weight; row itself when the model is not rotated.
func (m *mtpDrafter) plain(row []float32, hidden bool) []float32 {
	if m.unrot == nil {
		return row
	}
	r := slices.Clone(row)
	m.unrot(r)
	if hidden {
		for i := range r {
			r[i] *= m.final[i]
		}
	}
	return r
}

// mtpKeep is how many hidden states before the entries the drafter keeps, to go back to a mark of
// the sequence without losing the entries before it: the next request's prompt goes back to the
// end of the last one's (engine.go's marks), which is behind the answer.
const mtpKeep = 4096

// mtpStart is the most positions the layer reads before its first draft when it starts anew or
// is that far behind (a long prompt): the model's hidden state at each holds what came before
// it, and the layer's own attention over the positions before these is not worth a call per
// mtpSeq of them.
const mtpStart = 512

// routedMTPStart is mtpStart of a layer with a mixture of experts of its own (Qwen4's): each
// position costs its experts on the CPU besides the two calls, and its cache is short
// (routedMTPCache), so that it starts anew every few hundred tokens.
const routedMTPStart = 64

// mtpDrafts is the most drafts in a row the layer guesses (BONSAIAI_DEV=mtp.drafts overrides it): each
// after the first costs a call of the layer and is right less often.
var mtpDrafts = 2

// loadMTP opens the program of the multi-token prediction layer (Config.MTP).
func loadMTP(ctx context.Context, e *Engine, c Config) (*mtpDrafter, error) {
	ds, ok := e.sess.(*decode.Session)
	if !ok {
		return nil, fmt.Errorf("chat: drafts from the multi-token prediction layer need a model on the NPU's programs")
	}
	a, main, err := llm.LoadConfig(c.ModelConfig, "")
	if err != nil {
		return nil, err
	}
	_, mm, err := llm.LoadConfig(c.ModelConfig, a.Name+"-mtp")
	if err != nil {
		return nil, err
	}
	cm, ok := mm.(llm.Cached)
	if !ok {
		return nil, fmt.Errorf("chat: %s cannot run with a KV cache", filepath.Base(c.MTP[0]))
	}
	m := &mtpDrafter{e: e, k: mtpDrafts, base: -1}
	if _, routed := mm.(llm.Routed); routed {
		// a layer cut at its experts (Qwen4's): it reads the answer's positions alone
		m.start, m.answerOnly = routedMTPStart, true
	}
	if v, err := strconv.Atoi(devenv.Value("mtp.drafts")); err == nil && v > 0 {
		m.k = v
	}
	m.k = min(m.k, ds.Qs()[0]-1)
	if c.Rotated {
		r, ok := main.(llm.Rotator)
		if !ok {
			return nil, fmt.Errorf("chat: %s is not rotated", a.Name)
		}
		rot, err := r.Rotation()
		if err != nil {
			return nil, err
		}
		if m.unrot, err = llm.Unrotate(rot.Dim, llm.RotationSeed); err != nil {
			return nil, err
		}
		g, _, err := e.w.Get(rot.HeadNorm) // the rotated tables keep it as it is
		if err != nil {
			return nil, fmt.Errorf("chat: the final norm for the multi-token prediction layer: %w", err)
		}
		for _, v := range g {
			if rot.ZeroCentered {
				v++
			}
			m.final = append(m.final, v)
		}
	}
	if m.ids, err = readDraftVocab(c.MTP[0]); err != nil {
		return nil, err
	}
	m.guard.setVocab(m.ids)
	units := devenv.Value("mtp.units")
	if units == "ne" {
		units = ""
	}
	for i, pkg := range c.MTP {
		var ch *chain.Chain
		if i == 0 {
			ch, err = chain.OpenOn(ctx, e.dev, pkg, units)
		} else {
			ch, err = m.chains[0].Share(ctx, e.dev, pkg)
		}
		if err != nil {
			m.close()
			return nil, err
		}
		m.chains = append(m.chains, ch)
		if !ch.OnNPU() {
			e.logf("the multi-token prediction layer's program %s is NOT all on the NPU", filepath.Base(pkg))
		}
	}
	if m.sess, err = decode.New(m.chains[0].Program(context.WithoutCancel(ctx)), cm); err != nil {
		m.close()
		return nil, fmt.Errorf("chat: %s: %w", filepath.Base(c.MTP[0]), err)
	}
	for _, ch := range m.chains[1:] {
		if err := m.sess.Add(ch.Program(context.WithoutCancel(ctx))); err != nil {
			m.close()
			return nil, err
		}
	}
	// Auto-detect hidden-only MTP programs (exported with Options.Hidden, no lm_head on NPU):
	// load or build the CPU DraftScan index (cached on disk beside the MTP export); of a part of
	// the vocabulary (ids), the export's own (writeDraftScan: Qwen4's)
	{
		parts := m.chains[0].Parts()
		if len(parts) > 0 {
			shape := parts[len(parts)-1].Output.Shape
			vocab, isLogits := main.Output()
			hiddenDim := main.Hidden()
			if isLogits && len(shape) > 0 && shape[len(shape)-1] == hiddenDim && hiddenDim < vocab {
				headName := main.Embedding()
				if hm, ok := main.(interface{ Head() string }); ok && hm.Head() != "" {
					headName = hm.Head()
				}
				srcPath := c.Weights
				if cp, ok := e.w.(llm.CheckpointPath); ok {
					srcPath = cp.Path()
				}
				cachePath := filepath.Join(filepath.Dir(c.MTP[0]), draftScanFile)
				var ds *DraftScan
				if m.ids != nil {
					ds, err = LoadDraftScan(cachePath, len(m.ids), hiddenDim, 0, 0)
				} else {
					ds, err = LoadOrBuildDraftScan(cachePath, srcPath, e.w, headName, vocab, hiddenDim)
				}
				if err != nil {
					m.close()
					return nil, fmt.Errorf("chat: mtp draftscan: %w", err)
				}
				m.scan = ds
			}
		}
	}
	return m, nil
}

func (m *mtpDrafter) close() {
	if m.sess != nil {
		m.sess.Close()
		m.sess = nil
	}
	for i := len(m.chains) - 1; i >= 0; i-- {
		m.chains[i].Close()
	}
	m.chains = nil
}

// sync keeps what is of seq's beginning: the hidden states and the entries of positions whose
// tokens up to them are still those of seq.
func (m *mtpDrafter) sync(seq []int32) {
	n := 0
	for n < len(m.fed) && n < len(seq) && m.fed[n] == seq[n] {
		n++
	}
	m.fed = m.fed[:n]
	if n < m.hbase {
		m.hbase, m.hrows = n, nil
	} else if n < m.hbase+len(m.hrows) {
		m.hrows = m.hrows[:n-m.hbase]
	}
	// entry t read h_t and token t+1
	if m.base >= 0 && m.base+m.real > n-1 {
		m.real = max(n-1-m.base, 0)
		if m.real == 0 {
			m.base = -1
		}
	}
}

// record takes the model's final hidden states of the tokens fed[pos0:], which a call just kept;
// rows nil (a program without them) leaves a gap the entries cannot cross.
func (m *mtpDrafter) record(fed []int32, pos0 int, rows [][]float32) {
	if m.failed {
		return
	}
	m.sync(fed[:pos0])
	if len(m.fed) < pos0 {
		// tokens read without the layer (a prompt read a stage at a time, Engine.prefill): the
		// model's hidden states of them are not known, and those before them are behind a gap
		m.fed = append(m.fed, fed[len(m.fed):pos0]...)
		m.hbase, m.hrows = pos0, nil
	}
	m.fed = append(m.fed, fed[pos0:]...)
	if m.unrot != nil {
		plain := make([][]float32, len(rows))
		for i, r := range rows {
			plain[i] = m.plain(r, true)
		}
		rows = plain
	}
	if len(rows) != len(fed)-pos0 || pos0 != m.hbase+len(m.hrows) {
		m.hbase, m.hrows = len(fed), nil
		switch {
		case len(rows) == len(fed)-pos0:
			m.hbase, m.hrows = pos0, rows
		case len(rows) == 1 && len(fed) > pos0:
			// the last token's alone (a program that computes its last row): the drafts start
			// from it
			m.hbase, m.hrows = len(fed)-1, rows
		}
		return
	}
	m.hrows = append(m.hrows, rows...)
	// drop what is far behind the entries
	keep := m.hbase + len(m.hrows) - mtpKeep
	if m.base >= 0 {
		keep = min(keep, m.base+m.real)
	}
	if d := keep - m.hbase; d > 0 {
		m.hrows = slices.Delete(m.hrows, 0, d)
		m.hbase = keep
	}
}

// draft guesses up to k tokens after seq (the tokens fed and the one just picked), with the
// prompt's guess when that agrees with the layer's first and goes further (LookupDraft).
func (m *mtpDrafter) draft(seq []int32, k int) []int32 {
	m.lastDraftN = 0
	look := LookupDraft(seq, k)
	if m.failed || !m.guard.allow(seq) {
		return look
	}
	t0 := time.Now()
	d, err := m.guess(seq, min(k, m.k))
	if devenv.On("mtp.trace") {
		fmt.Fprintf(os.Stderr, "mtp.trace: the layer's draft %v (%v) in %.1f ms; hidden states of %d positions from %d, %d of the sequence's %d tokens recorded\n", d, err, float64(time.Since(t0).Microseconds())/1e3, len(m.hrows), m.hbase, len(m.fed), len(seq)-1)
	}
	if err != nil {
		m.failed = true
		m.e.logf("the multi-token prediction layer is off: %v", err)
		return look
	}
	if len(look) > len(d) && (len(d) == 0 || look[0] == d[0]) {
		return look
	}
	m.lastDraftN = len(d)
	return d
}

// guess reads the positions up to seq's last token and guesses k tokens after it.
func (m *mtpDrafter) guess(seq []int32, k int) ([]int32, error) {
	if k <= 0 {
		return nil, nil
	}
	last := len(seq) - 1 // the token picked, not fed yet
	m.sync(seq[:last])
	// entries go up to position last-1, whose token after it is seq[last]
	end := last // the entries to have: [base, end)
	if m.hbase+len(m.hrows) < end || end <= m.hbase {
		return nil, nil // the model's hidden state at last-1 is not known
	}
	start := cmp.Or(m.start, mtpStart)
	if m.base < 0 || m.base+m.real < m.hbase || end-m.base > m.sess.Cache() || end-(m.base+m.real) > start {
		// start anew from the hidden states known, start of them at most: a long prompt
		// would take a call per mtpSeq tokens before the first draft
		m.base = max(m.hbase, end-min(start, m.sess.Cache()/2))
		m.real = 0
		m.sess.Reset()
	}
	if err := m.sess.Truncate(m.real); err != nil {
		return nil, err
	}
	var logits, h []float32
	for t := m.base + m.real; t < end; {
		n := min(m.sess.Q(), end-t)
		rows := make([][]float32, n)
		for i := range rows {
			x, err := m.embed(seq[t+i+1])
			if err != nil {
				return nil, err
			}
			rows[i] = append(append(make([]float32, 0, 2*len(m.hrows[0])), m.plain(x[0], false)...), m.hrows[t+i-m.hbase]...)
		}
		var err error
		// Non-final catch-up batches only need to populate the single layer's KV cache;
		// attention, o_proj, MLP and the LM head are unused until the final batch.
		if t+n < end {
			if err = m.sess.StepKVOnly(rows); err != nil {
				m.sess.Reset()
				m.base = -1
				return nil, err
			}
		} else {
			if logits, err = m.sess.Step(rows); err != nil {
				m.sess.Reset()
				m.base = -1
				return nil, err
			}
			h = m.sess.Hidden()
			if h == nil && m.scan != nil {
				h = logits // hidden-only MTP program outputs h directly as y
			}
		}
		t += n
		m.real += n
	}
	if m.scan == nil && m.ids != nil && len(logits) != len(m.ids) {
		return nil, fmt.Errorf("chat: the multi-token prediction layer gave %d logits for a vocabulary of %d", len(logits), len(m.ids))
	}
	drafts := []int32{m.token(logits)}
	for len(drafts) < k {
		x, err := m.embed(drafts[len(drafts)-1])
		if err != nil {
			return nil, err
		}
		if h == nil {
			break
		}
		if logits, err = m.sess.Step([][]float32{append(append([]float32{}, m.plain(x[0], false)...), h...)}); err != nil {
			return nil, err
		}
		h = m.sess.Hidden()
		if h == nil && m.scan != nil {
			h = logits
		}
		drafts = append(drafts, m.token(logits))
	}
	// back to the entries read for real
	return drafts, m.sess.Truncate(m.real)
}

// token is the draft the logits (or hidden state when DraftScan is active) give.
func (m *mtpDrafter) token(logits []float32) int32 {
	if m.scan != nil {
		i := m.scan.ScanTop(logits, devenv.Int("mtp.scan.top", m.scan.TopClusters))
		if m.ids != nil {
			return m.ids[i]
		}
		return i
	}
	i := argmax(logits)
	if m.ids != nil {
		return m.ids[i]
	}
	return i
}
