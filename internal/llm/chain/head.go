package chain

import (
	"context"
	"fmt"
	"slices"

	bonsaiai "github.com/shibukawa/bonsaiai"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// borrowedHead is the last part of a chain made by Share that reads prompts (its input last picks
// the row whose logits it gives) run as the other chain's last part on that row alone: the same
// layers (Start, Layers) and inputs of one row, so the prompt's program does not hold the head's
// weights again. gpt-oss-20b's head is 553 MB of the HTP's process domain, which the prompt's and
// the step's programs each filled (a long prompt's cache then did not register).
type borrowedHead struct {
	from  *Chain             // whose loaded tier's last part runs
	names []string           // the inputs copied by row (all but last)
	ins   []*bonsaiai.Buffer // this chain's, of names, rows of the step's tokens each
	last  *bonsaiai.Buffer
	rows  int
	out   *bonsaiai.Buffer // this chain's y
}

// borrowHead makes the last part lp (part i) of the tier t being loaded a borrowedHead of
// c.borrow's last part when it can be one: nil when it cannot (the part takes no last, the other
// chain's last part is of other layers or takes inputs that are not of one row of these), on a
// backend other than the HTP's, or with BONSAIAI_DEV=chain.borrowhead=off.
func (c *Chain) borrowHead(t *tier, lp llm.PartRecord, i int) (*Part, error) {
	// on the HTP alone for now (its process domain is what runs out); the other backends' chains
	// load as they did
	if c.borrow == nil || c.dev.Info().Backend != "qnn" || devenv.IsOff("chain.borrowhead") {
		return nil, nil
	}
	src := c.borrow.cur.parts[len(c.borrow.cur.parts)-1]
	if src.head != nil || src.Start != lp.Start || src.Layers != lp.Layers || !slices.Equal(src.Output.Shape, lp.Output.Shape) {
		return nil, nil
	}
	srcIn := map[string][]int{}
	for _, f := range src.Inputs {
		srcIn[f.Name] = f.Shape
	}
	rows := 0
	var lastShape []int
	for _, f := range lp.Inputs {
		if f.Name == "last" {
			lastShape = f.Shape
			continue
		}
		s, ok := srcIn[f.Name]
		if !ok || len(s) != len(f.Shape) || len(s) < 2 || s[1] != 1 || f.Shape[1] <= 1 {
			return nil, nil // not an input of one row of the other's (x, moe_o_N: (1, rows, ...))
		}
		if !slices.Equal(s[2:], f.Shape[2:]) || (rows != 0 && rows != f.Shape[1]) {
			return nil, nil
		}
		rows = f.Shape[1]
		delete(srcIn, f.Name)
	}
	if lastShape == nil || len(srcIn) != 0 || rows == 0 || len(lastShape) != 3 || lastShape[2] != rows {
		return nil, nil
	}
	h := &borrowedHead{from: c.borrow, rows: rows}
	p := &Part{PartRecord: lp, Placement: src.Placement, Cached: true, head: h}
	bytes := func(sh []int) int {
		n := 2
		for _, d := range sh {
			n *= d
		}
		return n
	}
	for _, f := range lp.Inputs {
		var b *bonsaiai.Buffer
		switch {
		case f.Name == "x" && i > 0:
			b = t.out
		case t.outputs[f.Name] != nil:
			b = t.outputs[f.Name]
			t.passed[f.Name] = true
		default:
			if b = t.inputs[f.Name]; b == nil {
				var err error
				if b, err = c.dev.AllocBuffer(bytes(f.Shape)); err != nil {
					return nil, err
				}
				t.bufs = append(t.bufs, b)
				t.inputs[f.Name], t.inShape[f.Name] = b, f.Shape
			}
		}
		if b.Size() < bytes(f.Shape) {
			return nil, fmt.Errorf("chain: the head borrowed takes %s of %d bytes, it has %d", f.Name, bytes(f.Shape), b.Size())
		}
		p.ins = append(p.ins, b)
		if f.Name == "last" {
			h.last = b
		} else {
			h.names, h.ins = append(h.names, f.Name), append(h.ins, b)
		}
	}
	out, err := c.dev.AllocBuffer(bytes(lp.Output.Shape))
	if err != nil {
		return nil, err
	}
	t.bufs = append(t.bufs, out)
	h.out = out
	p.outs = []*bonsaiai.Buffer{out}
	return p, nil
}

// run runs the other chain's last part on the row last picks and copies its logits out; zeros
// when last picks none (as the part's own LastRow gives).
func (h *borrowedHead) run(ctx context.Context) error {
	row := -1
	lb := h.last.Bytes()
	for j := 0; 2*j+1 < len(lb) && j < h.rows; j++ {
		if lb[2*j] != 0 || lb[2*j+1] != 0 {
			row = j
		}
	}
	if row < 0 {
		clear(h.out.Bytes())
		return nil
	}
	src := h.from.cur.parts[len(h.from.cur.parts)-1]
	byName := map[string]*bonsaiai.Buffer{}
	k := 0
	for _, a := range src.g.Args() {
		if a.Kind != bonsaiai.ArgOutput {
			byName[a.Name] = src.ins[k]
			k++
		}
	}
	for j, n := range h.names {
		dst := byName[n]
		w := dst.Size()
		copy(dst.Bytes(), h.ins[j].Bytes()[row*w:(row+1)*w])
		dst.SyncToDevice(0, w)
	}
	if err := src.req.Run(ctx); err != nil {
		return err
	}
	y := src.outs[len(src.outs)-1]
	for _, b := range src.outs {
		if b == h.from.cur.out {
			y = b
		}
	}
	y.SyncFromDevice(0, y.Size())
	copy(h.out.Bytes(), y.Bytes())
	return nil
}

// run runs the part: its request, or the other chain's head (borrowedHead).
func (p *Part) run(ctx context.Context) error {
	if p.head != nil {
		return p.head.run(ctx)
	}
	return p.req.Run(ctx)
}

// outNames is the names of the part's outputs.
func (p *Part) outNames() []string {
	if p.head != nil {
		return []string{"y"}
	}
	var names []string
	for _, a := range p.g.Args() {
		if a.Kind == bonsaiai.ArgOutput {
			names = append(names, a.Name)
		}
	}
	return names
}

// Reserve holds about n bytes of memory shared with the NPU, registered with the chain's attention
// program over its longest chunk (as the cache's chunks are), until release: on the HTP, whose
// contexts go to the first of its process domains with room, the chains loaded meanwhile leave
// that room in the domain of this chain's attention for the cache's chunks. gpt-oss-20b: the
// prompt's parts filled the step's domain (2.8 GB), and a long prompt's chunks did not register
// there (copied at each call); putting the attention programs in another domain instead cost
// 3 ms a call between domains (20 → 5 tokens/s). Nothing for a chain not split at its attention.
func (c *Chain) Reserve(n int64) (release func()) {
	var bufs []*bonsaiai.Buffer
	if a := c.cur.attn; a != nil && a.g != nil {
		for got := int64(0); got < n; {
			b, err := a.g.AllocInput(a.k)
			if err != nil || b == nil {
				break
			}
			bufs, got = append(bufs, b), got+int64(b.Size())
		}
	}
	return func() {
		for _, b := range bufs {
			b.Close()
		}
		bufs = nil
	}
}
