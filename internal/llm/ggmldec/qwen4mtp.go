package ggmldec

import (
	"context"
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// Qwen4's multi-token prediction layer (llama.cpp's llama_model_qwen4exp::graph_mtp), on the
// CPU with its weights and cache (the HTP's mapping is full). At position t it reads the trunk's
// final streams at t (before the output mixer) and the embedding of token t+1, and its logits
// guess token t+2; it guesses further from its own final streams, a token a call. As Q35's
// (q35mtp.go) its cache holds an entry for each position it read, its attention sees [lo, ...).

// q4mtp is the layer's state: whether it runs, the drafts a Draft guesses, its cache's entries
// [lo, real) read for real, the trunk's streams at the sequence's last position (its next token
// is not known yet), its graphs on a scheduler of their own.
type q4mtp struct {
	on       bool
	drafts   int
	lo, real int
	last     []float32
	sched    *ggml.Scheduler
	g        *q4mtpGraph
}

type q4mtpMark struct {
	lo, real int
	last     []float32
}

func (s *q4mtp) mark() q4mtpMark {
	return q4mtpMark{lo: s.lo, real: s.real, last: append([]float32(nil), s.last...)}
}

func (s *q4mtp) back(k q4mtpMark) { s.lo, s.real, s.last = k.lo, k.real, k.last }

// forget keeps the entries before position pos and drops the streams: the next call's rows bring
// them back.
func (s *q4mtp) forget(pos int) {
	s.real = min(s.real, max(pos-1, 0))
	s.lo = min(s.lo, s.real)
	s.last = nil
}

func (s *q4mtp) close() {
	if s.g != nil {
		s.g.c.Free()
		s.g = nil
	}
	if s.sched != nil {
		s.sched.Free()
		s.sched = nil
	}
}

// HasMTP reports whether the file has the layer.
func (m *Qwen4) HasMTP() bool { return m.hasMTP }

// UseMTP turns the layer on: Draft guesses with it, and every call feeds it.
func (m *Qwen4) UseMTP() error {
	if !m.hasMTP {
		return fmt.Errorf("ggmldec: the file has no multi-token prediction layer")
	}
	if m.mtp.sched == nil {
		var bes []ggml.Backend
		for _, d := range m.devs[1:] {
			bes = append(bes, d.be)
		}
		s, err := m.l.NewScheduler(append(bes, m.devs[0].be), graphNodes)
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
	if m.last != nil { // built without the streams' output
		m.last.c.Free()
		m.last = nil
	}
	return nil
}

// SetMTPDrafts sets the drafts a Draft guesses, 1 to MaxMTPDrafts.
func (m *Qwen4) SetMTPDrafts(n int) { m.mtp.drafts = max(1, min(n, MaxMTPDrafts)) }

// CanDraft: the layer guesses drafts once it runs.
func (m *Qwen4) CanDraft() bool { return m.mtp.on }

// Draft guesses up to the drafts set tokens after anchor, the next token: none until a call has
// given the layer the trunk's streams.
func (m *Qwen4) Draft(_ context.Context, anchor int32) ([]int32, error) {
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
// read from position start; m.hid the last rows' streams from m.hidPos): the one the last call
// left pending, then the call's rows but its last.
func (m *Qwen4) mtpFeed(toks []int32, start int) error {
	W := m.Cfg.HC * m.Cfg.Hidden
	if len(m.hid) == 0 {
		return nil
	}
	end := m.pos - 1
	var h []float32
	var next []int32
	from := m.hidPos
	if m.mtp.last != nil && m.mtp.real == start-1 && m.hidPos == start {
		from = start - 1
		h = append(h, m.mtp.last...)
		next = append(next, toks[0])
	} else {
		m.mtp.lo = max(m.mtp.lo, m.hidPos)
		if m.mtp.real < m.hidPos {
			m.mtp.lo = m.hidPos
		}
	}
	if m.hidPos < end {
		h = append(h, m.hid[:(end-m.hidPos)*W]...)
		next = append(next, toks[m.hidPos+1-start:end+1-start]...)
	}
	if len(next) > 0 {
		if _, _, err := m.mtpRun(h, next, from, false); err != nil {
			return err
		}
	}
	m.mtp.real = end
	m.mtp.last = append(m.mtp.last[:0], m.hid[(end-m.hidPos)*W:(end-m.hidPos+1)*W]...)
	return nil
}

type q4mtpGraph struct {
	key            graphKey
	c              *ggml.Ctx
	g              ggml.Graph
	b              *q4builder
	inHid          ggml.Tensor
	logits, hidden ggml.Tensor // with the head: the last row's
}

// mtpRun runs the layer on rows at positions [pos, pos+n): the trunk's streams h and the next
// tokens. With head it returns the last row's logits and its final streams.
func (m *Qwen4) mtpRun(h []float32, next []int32, pos int, head bool) ([]float32, []float32, error) {
	n := len(next)
	if pos+n > m.ctx {
		return nil, nil, fmt.Errorf("ggmldec: the MTP layer past the cache's %d positions", m.ctx)
	}
	emb, err := m.tok.get(next)
	if err != nil {
		return nil, nil, err
	}
	kv := min(m.ctx, (pos+n+kvPad-1)/kvPad*kvPad)
	key := graphKey{n: n, kv: kv, all: head}
	g := m.mtp.g
	if g == nil || g.key != key {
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
		ggml.Set(m.l, b.inMask, causalMask(b.n, b.kv, 0, b.start, b.lo, 0))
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
	hOut := make([]float32, m.Cfg.HC*m.Cfg.Hidden)
	ggml.Get(m.l, g.hidden, hOut)
	return lg, hOut, nil
}

// mtpGraph builds the layer for key's rows: the streams normed (all HC*Hidden values) and the
// token's embedding normed and copied to each stream, side by side, projected, then the layer's
// attention and mixture of experts between its mixers of the streams, and for a draft its own
// output mixer and the output layer.
func (m *Qwen4) mtpGraph(key graphKey) (*q4mtpGraph, error) {
	c, err := m.l.NewCtx(4096, 2048)
	if err != nil {
		return nil, err
	}
	g := c.Graph(2048)
	b := &q4builder{m: m, c: c, g: g, n: key.n, kv: key.kv}
	cfg, n := &m.Cfg, int64(key.n)
	E, HC := int64(cfg.Hidden), int64(cfg.HC)
	il := cfg.Layers
	b.inEmb = c.Input(c.New2D(ggml.F32, E, n))
	inHid := c.Input(c.New2D(ggml.F32, E*HC, n))
	b.inPos = c.Input(c.New1D(ggml.I32, 4*n))
	b.inMask = c.Input(c.New2D(ggml.F16, int64(b.kv), n))
	b.inIdx = c.Input(c.New1D(ggml.I64, n))
	wide := c.New3D(ggml.F32, E, HC, n)
	hn := c.Reshape3D(b.norm(inHid, b.wt(il, "nextn.hnorm.weight")), E, HC, n)
	en := c.Repeat(c.Reshape3D(b.norm(b.inEmb, b.wt(il, "nextn.enorm.weight")), E, 1, n), wide)
	res := c.Reshape3D(c.MulMat(b.wt(il, "nextn.eh_proj.weight"), c.Reshape2D(c.Concat(en, hn, 0), 2*E, HC*n)), E, HC, n)
	cur, inj := b.hcMix(res, b.wt(il, "hc_attn_norm.weight"), b.wt(il, "hc_attn_down_inject.weight"), b.wt(il, "hc_attn_up.weight"), true)
	cur = b.attention(il, cur)
	mg := &q4mtpGraph{key: key, c: c, g: g, b: b, inHid: inHid}
	if key.all { // a draft: the last row's streams and logits
		res = b.hcCombine(res, cur, inj)
		cur, inj = b.hcMix(res, b.wt(il, "hc_ffn_norm.weight"), b.wt(il, "hc_ffn_down_inject.weight"), b.wt(il, "hc_ffn_up.weight"), true)
		res = b.hcCombine(res, b.moe(il, cur), inj)
		last := b.lastStreams(res, 1)
		x, _ := b.hcMix(last, b.wt(il, "nextn.hc_head_norm.weight"), b.wt(il, "nextn.hc_head_down.weight"), b.wt(il, "nextn.hc_head_up.weight"), false)
		mg.hidden = c.Output(c.Cont(c.Reshape2D(c.Cont(last), E*HC, 1)))
		mg.logits = c.Output(c.MulMat(b.top("output.weight"), x))
		c.Expand(g, mg.hidden)
		c.Expand(g, mg.logits)
	}
	// feeding the layer, its graph is the cache's writes alone (the attention's side writes)
	return mg, nil
}
