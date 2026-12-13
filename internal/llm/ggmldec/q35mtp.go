package ggmldec

import (
	"context"
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// The multi-token prediction layer (llama.cpp's llama_model_qwen35::graph_mtp; BonsaiAI's
// qwen35.MTP): at position t it reads the trunk's final hidden state h_t (normed) and the
// embedding of token t+1, and its logits guess token t+2. Its one full attention layer has a
// cache of its own, an entry for each position it read; its rope sees relative positions only,
// so it starts anywhere the trunk's hidden states are known (the last mtpRows of a call). It
// guesses further from its own final hidden state, a token a call.

// mtpRows is the most rows of a call whose hidden states the trunk keeps for the layer.
const mtpRows = 16

// MaxMTPDrafts is the most drafts the layer guesses after the next token (a check reads the
// next token and these: CheckRowsN).
const MaxMTPDrafts = CheckRowsN - 1

// mtpState is the layer's: whether it runs, its cache's entries [lo, real) read for real (the
// entry at t needs token t+1), the trunk's last hidden state (at the sequence's last position:
// the next token is not known yet), and its graphs on a scheduler of their own.
type mtpState struct {
	on       bool
	drafts   int // the drafts a Draft guesses (SetMTPDrafts)
	lo, real int
	last     []float32
	sched    *ggml.Scheduler
	g        *mtpGraph
}

// mtpMark is the layer's state before a check of drafts.
type mtpMark struct {
	lo, real int
	last     []float32
}

func (s *mtpState) mark() mtpMark {
	return mtpMark{lo: s.lo, real: s.real, last: append([]float32(nil), s.last...)}
}

func (s *mtpState) back(k mtpMark) { s.lo, s.real, s.last = k.lo, k.real, k.last }

// forget keeps the entries before the sequence's position pos (a rewind) and drops the hidden
// state: the next call's rows bring it back.
func (s *mtpState) forget(pos int) {
	s.real = min(s.real, max(pos-1, 0))
	s.lo = min(s.lo, s.real)
	s.last = nil
}

func (s *mtpState) close() {
	if s.g != nil {
		s.g.c.Free()
		s.g = nil
	}
	if s.sched != nil {
		s.sched.Free()
		s.sched = nil
	}
}

// UseMTP turns the layer on (its weights in the file): Draft guesses with it, and every call
// feeds it. It is off by default.
func (m *Q35) UseMTP() error {
	if !m.hasMTP {
		return fmt.Errorf("ggmldec: the file has no multi-token prediction layer")
	}
	if m.mtp.sched == nil {
		s, err := m.l.NewScheduler([]ggml.Backend{m.be, m.cpu}, graphNodes)
		if err != nil {
			return err
		}
		m.mtp.sched = s
	}
	m.mtp.on = true
	if m.mtp.drafts == 0 {
		m.mtp.drafts = 1
	}
	m.mtp.forget(0)
	if m.last != nil { // built without the hidden states' output
		m.last.c.Free()
		m.last = nil
	}
	return nil
}

// SetMTPDrafts sets the drafts a Draft guesses, 1 to MaxMTPDrafts (1 by default: on HTP0 a
// check of 2 rows costs 1.4 steps, of 4 rows 2 steps, so further drafts rarely pay).
func (m *Q35) SetMTPDrafts(n int) { m.mtp.drafts = max(1, min(n, MaxMTPDrafts)) }

// HasMTP reports whether the file has the layer.
func (m *Q35) HasMTP() bool { return m.hasMTP }

// CanDraft: the layer guesses drafts once it runs.
func (m *Q35) CanDraft() bool { return m.mtp.on }

// Draft guesses up to MTPDrafts tokens after anchor, the next token (the logits of the
// sequence's last position picked it): none until a call has given the layer a hidden state.
func (m *Q35) Draft(_ context.Context, anchor int32) ([]int32, error) {
	if !m.mtp.on || m.mtp.last == nil || m.pos < 1 {
		return nil, nil
	}
	h, tok, p := m.mtp.last, anchor, m.pos-1
	var drafts []int32
	for len(drafts) < m.mtp.drafts && p+1 < m.ctx {
		lg, hOut, err := m.mtpRun(h, []int32{tok}, p, true)
		if err != nil {
			return nil, err
		}
		d := argmaxF(lg)
		drafts = append(drafts, d)
		h, tok, p = hOut, d, p+1
	}
	return drafts, nil
}

// mtpFeed reads into the layer the positions whose next token the last call made known (toks
// were read from position start; m.hid holds the last rows' hidden states from m.hidPos): the
// one before start (the hidden state the last call left, toks[0] its next token), then the
// call's rows but its last.
func (m *Q35) mtpFeed(toks []int32, start int) error {
	H := m.Cfg.Hidden
	if len(m.hid) == 0 {
		return nil
	}
	end := m.pos - 1 // the last position: its next token is not known yet
	var h []float32
	var next []int32
	from := m.hidPos
	if m.mtp.last != nil && m.mtp.real == start-1 && m.hidPos == start {
		// the entry the last call left pending, then this call's rows: one run
		from = start - 1
		h = append(h, m.mtp.last...)
		next = append(next, toks[0])
	} else {
		m.mtp.lo = max(m.mtp.lo, m.hidPos) // a gap: the layer starts anew at the rows kept
		if m.mtp.real < m.hidPos {
			m.mtp.lo = m.hidPos
		}
	}
	if m.hidPos < end {
		h = append(h, m.hid[:(end-m.hidPos)*H]...)
		next = append(next, toks[m.hidPos+1-start:end+1-start]...)
	}
	if len(next) > 0 {
		if _, _, err := m.mtpRun(h, next, from, false); err != nil {
			return err
		}
	}
	m.mtp.real = end
	m.mtp.last = append(m.mtp.last[:0], m.hid[(end-m.hidPos)*H:(end-m.hidPos+1)*H]...)
	return nil
}

// mtpRun runs the layer on rows at positions [pos, pos+n): hidden states h and the next tokens.
// With head it returns the last row's logits and its final hidden state.
func (m *Q35) mtpRun(h []float32, next []int32, pos int, head bool) ([]float32, []float32, error) {
	n := len(next)
	if pos+n > m.ctx {
		return nil, nil, fmt.Errorf("ggmldec: the MTP layer past the cache's %d positions", m.ctx)
	}
	emb, err := m.embed(next)
	if err != nil {
		return nil, nil, err
	}
	kv := min(m.ctx, (pos+n+kvPad-1)/kvPad*kvPad)
	key := graphKey{n: n, kv: kv, all: head}
	g := m.mtp.g
	fresh := g == nil || g.key != key
	if fresh {
		if g != nil {
			g.c.Free()
		}
		if g, err = m.mtpGraph(key); err != nil {
			m.mtp.g = nil
			return nil, nil, err
		}
		m.mtp.g = g
		if err := m.mtp.sched.Alloc(g.g); err != nil {
			return nil, nil, err
		}
	}
	b := g.b
	b.start, b.lo = pos, m.mtp.lo
	ggml.Set(m.l, b.inEmb, emb)
	ggml.Set(m.l, g.inHid, h)
	ggml.Set(m.l, b.inPos, b.positions())
	if head { // feeding runs no attention: the mask is not in its graph
		ggml.Set(m.l, b.inMask, b.mask())
	}
	ggml.Set(m.l, b.inIdx, b.indices())
	if err := m.mtp.sched.Compute(g.g); err != nil {
		return nil, nil, err
	}
	if !head {
		return nil, nil, nil
	}
	lg := make([]float32, m.Cfg.Vocab)
	ggml.Get(m.l, g.logits, lg)
	hOut := make([]float32, m.Cfg.Hidden)
	ggml.Get(m.l, g.hidden, hOut)
	return lg, hOut, nil
}

type mtpGraph struct {
	key            graphKey
	c              *ggml.Ctx
	g              ggml.Graph
	b              *builder
	inHid          ggml.Tensor
	logits, hidden ggml.Tensor // with the head: the last row's
}

// mtpGraph builds the layer for key's rows (graph_mtp): the token's embedding and the hidden
// state, each normed, concatenated and projected, then a full attention layer and its MLP, the
// shared head's norm and, for a draft, the output layer.
func (m *Q35) mtpGraph(key graphKey) (*mtpGraph, error) {
	c, err := m.l.NewCtx(1024, 1024)
	if err != nil {
		return nil, err
	}
	g := c.Graph(1024)
	b := &builder{m: m, c: c, g: g, n: key.n, kv: key.kv}
	cfg, n := &m.Cfg, int64(key.n)
	il := cfg.Layers
	b.inEmb = c.Input(c.New2D(ggml.F32, int64(cfg.Hidden), n))
	inHid := c.Input(c.New2D(ggml.F32, int64(cfg.Hidden), n))
	b.inPos = c.Input(c.New1D(ggml.I32, 4*n))
	b.inMask = c.Input(c.New2D(ggml.F16, int64(b.kv), n))
	b.inIdx = c.Input(c.New1D(ggml.I64, n))
	e := b.norm(b.inEmb, b.wt(il, "nextn.enorm.weight"))
	hh := b.norm(inHid, b.wt(il, "nextn.hnorm.weight"))
	cur := c.MulMat(b.wt(il, "nextn.eh_proj.weight"), c.Concat(e, hh, 0))
	res := cur
	cur = b.attention(il, b.norm(cur, b.wt(il, "attn_norm.weight")))
	cur = b.ffn(il, c.Add(cur, res))
	mg := &mtpGraph{key: key, c: c, g: g, b: b, inHid: inHid}
	if key.all { // a draft: the last row's state and logits
		norm, ok := m.w[fmt.Sprintf("blk.%d.nextn.shared_head_norm.weight", il)]
		if !ok {
			norm = m.w["output_norm.weight"]
		}
		h := b.norm(b.lastRows(cur, 1), norm)
		mg.hidden = c.Output(h)
		mg.logits = c.Output(c.MulMat(b.head(), h))
		c.Expand(g, mg.hidden)
		c.Expand(g, mg.logits)
	}
	// feeding the layer, its graph is the cache's writes alone (attention's side writes): the
	// rest of the layer is not run
	return mg, nil
}

func argmaxF(x []float32) int32 {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return int32(best)
}
