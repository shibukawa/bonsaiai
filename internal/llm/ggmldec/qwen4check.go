package ggmldec

import (
	"context"
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// Checks of drafts on Qwen4 (chat's flmLM): the next token and up to checkRows-1 drafts (CheckRowsN: on ggml-hexagon a check of 8 rows of this MoE costs 3.3
// steps, 4 rows 2.0) read in
// one call, every row's logits kept. The windows and recurrent states before the check are
// copied aside on their devices, and the check's graph keeps what each Gated DeltaNet layer's
// recurrence and the n-gram embedding's convolution read of its rows (q4pend), so that a check
// that keeps fewer rows puts the states back and replays those recurrences for the kept rows
// alone (replay), not the model. The keys and values past the kept rows are never read: masked,
// then overwritten.

// q4pend are a check's rows into a Gated DeltaNet layer's recurrence: q, k, v, the decay's log g,
// beta (as GatedDeltaNet reads them) and the short convolution's input rows.
type q4pend struct{ q, k, v, g, beta, qkv ggml.Tensor }

// CanCheck: drafts are checked in one call of up to CheckRows rows.
func (m *Qwen4) CanCheck() bool { return true }

// CheckRows is the most tokens a check reads.
func (m *Qwen4) CheckRows() int { return m.checkRows }

// Check reads toks (the next token, then drafts) in one call and keeps every row's logits.
func (m *Qwen4) Check(_ context.Context, toks []int32) error {
	if len(toks) == 0 || len(toks) > m.checkRows {
		return fmt.Errorf("ggmldec: a check of %d rows (1 to %d)", len(toks), m.checkRows)
	}
	for _, il := range sortedKeys(m.conv) {
		m.l.Copy(m.conv[il], m.bconv[il])
		m.l.Copy(m.ssm[il], m.bssm[il])
	}
	if m.pleWin != nil {
		m.l.Copy(m.pleWin, m.pleWinB)
	}
	pos, prev, mtp := m.pos, append([]int32(nil), m.prev...), m.mtp.mark()
	lg, err := m.Forward(toks, true)
	if err != nil {
		return err
	}
	m.check = q4checked{pos: pos, toks: append([]int32(nil), toks...), logits: lg, prev: prev, mtp: mtp}
	return nil
}

// q4checked is a check in flight: where it started, its tokens, every row's logits, the tokens
// before it and the MTP layer's state.
type q4checked struct {
	pos    int
	toks   []int32
	logits []float32
	prev   []int32
	mtp    q4mtpMark
}

// CheckRow is the logits after the check's token i.
func (m *Qwen4) CheckRow(i int) []float32 {
	v := m.Cfg.Vocab
	return m.check.logits[i*v : (i+1)*v]
}

// Commit keeps the check's first n tokens: all, as they are; fewer, the states put back and the
// kept rows' recurrences replayed.
func (m *Qwen4) Commit(n int) error {
	c := m.check
	m.check = q4checked{}
	if n < 1 || n > len(c.toks) {
		return fmt.Errorf("ggmldec: %d of %d checked rows kept", n, len(c.toks))
	}
	if n == len(c.toks) {
		return nil
	}
	for _, il := range sortedKeys(m.conv) {
		m.l.Copy(m.bconv[il], m.conv[il])
		m.l.Copy(m.bssm[il], m.ssm[il])
	}
	if m.pleWin != nil {
		m.l.Copy(m.pleWinB, m.pleWin)
	}
	if err := m.replay(n); err != nil {
		return err
	}
	m.pos = c.pos + n
	np := len(c.prev)
	hist := append(c.prev, c.toks[:n]...)
	m.prev = append([]int32(nil), hist[len(hist)-np:]...)
	if m.mtp.on {
		m.mtp.back(c.mtp)
		m.hid = m.hid[:n*m.Cfg.HC*m.Cfg.Hidden] // the check's rows, from c.pos
		m.hidPos = c.pos
		return m.mtpFeed(c.toks[:n], c.pos)
	}
	return nil
}

// replay runs, from the states put back, the recurrences of the check's first n rows: each Gated
// DeltaNet layer's window and state, and the n-gram embedding's window.
func (m *Qwen4) replay(n int) error {
	if m.rlast == nil || m.rlast.key.n != n {
		if m.rlast != nil {
			m.rlast.c.Free()
			m.rlast = nil
		}
		c, err := m.l.NewCtx(64*len(m.pend)+16, 32*len(m.pend)+16)
		if err != nil {
			return err
		}
		g := c.Graph(32*len(m.pend) + 16)
		side := func(t ggml.Tensor) { c.Expand(g, t) }
		cfg := &m.Cfg
		S, Hk, Hv := int64(cfg.State), int64(cfg.KHeads), int64(cfg.VHeads)
		ch, ck, k := int64(cfg.ConvChannels()), int64(cfg.ConvK), int64(n)
		for _, il := range sortedKeys(m.conv) {
			p := m.pend[il]
			qkv := c.Reshape3D(c.View1D(p.qkv, ch*k, 0), ch, k, 1)
			states := c.Reshape3D(m.conv[il], ck-1, ch, 1)
			convIn := c.Concat(states, c.Transpose(qkv), 0)
			tail := c.View3D(convIn, ck-1, ch, 1, convIn.Nb[1], convIn.Nb[2], uintptr(k)*convIn.Nb[0])
			side(c.Cpy(tail, states))
			v4 := func(t ggml.Tensor, n0, n1 int64) ggml.Tensor {
				return c.Reshape4D(c.View1D(t, n0*n1*k, 0), n0, n1, k, 1)
			}
			state := c.Reshape4D(m.ssm[il], S, S, Hv, 1)
			res := c.GatedDeltaNet(v4(p.q, S, Hk), v4(p.k, S, Hk), v4(p.v, S, Hv), v4(p.g, 1, Hv), v4(p.beta, 1, Hv), state)
			f := func(x int64) uintptr { return m.l.RowSize(res.Type, x) }
			newState := c.View4D(res, S, S, Hv, 1, f(S), f(S*S), f(S*S*Hv), f(S*Hv*k))
			side(c.Cpy(newState, state))
		}
		if m.pleWin != nil {
			wide, hist := m.pleWin.Ne[0], m.pleWin.Ne[1]
			padded := c.Concat(m.pleWin, c.View2D(m.plePend, wide, k, m.plePend.Nb[1], 0), 1)
			side(c.Cpy(c.View2D(padded, wide, hist, padded.Nb[1], uintptr(k)*padded.Nb[1]), m.pleWin))
		}
		m.rlast = &q4graph{key: graphKey{n: n}, c: c, g: g}
		if err := m.rsched.Alloc(g); err != nil {
			m.rlast.c.Free()
			m.rlast = nil
			return err
		}
	}
	return m.rsched.Compute(m.rlast.g)
}
