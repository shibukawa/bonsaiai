package decode

import (
	"io"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai"
)

// wholeProgram is a whole program (its cache inside) of q tokens per step over a cache of t: each
// row's logits are its token times 1 to odV plus a hundredth of the sum of the cache, and the
// rows it adds to the cache its tokens. cache is the cache input's memory (nil: its own).
func wholeProgram(q, t int, cache []byte) Program {
	const odV = 4
	if cache == nil {
		cache = make([]byte, 2*t)
	}
	p := Program{
		In:       map[string][]byte{"x": make([]byte, 2*q), "kv_k_0": cache},
		InShape:  map[string][]int{"x": {1, q, 1}, "kv_k_0": {1, 1, t, 1}},
		Out:      map[string][]byte{"y": make([]byte, 2*q*odV), "kv_k_0_new": make([]byte, 2*q)},
		OutShape: map[string][]int{"y": {1, q, odV}, "kv_k_0_new": {1, 1, q, 1}},
	}
	p.Run = func() error {
		x, c := dec(p.In["x"]), dec(p.In["kv_k_0"])
		var sum float32
		for _, v := range c {
			sum += v
		}
		y := make([]float32, q*odV)
		for r := range q {
			for v := range odV {
				y[r*odV+v] = x[r]*float32(v+1) + sum/100
			}
		}
		bonsaiai.EncodeF16(p.Out["y"], y)
		bonsaiai.EncodeF16(p.Out["kv_k_0_new"], x)
		return nil
	}
	return p
}

type countCloser struct{ n *int }

func (c countCloser) Close() error { *c.n++; return nil }

var _ io.Closer = countCloser{}

// A program on demand (AddOnDemand) is opened for the steps of more tokens than the session's
// others take and closed after two steps of one token, and the session computes what it does with
// both programs loaded all along: the same logits at every step, the prompt's steps and the
// generated tokens', a prompt's last token alone between them not closing it.
func TestOnDemand(t *testing.T) {
	const T = 32
	both, err := New(wholeProgram(1, T, nil), fakeModel{})
	if err != nil {
		t.Fatal(err)
	}
	if err := both.Add(wholeProgram(4, T, both.progs[0].p.In["kv_k_0"])); err != nil {
		t.Fatal(err)
	}
	od, err := New(wholeProgram(1, T, nil), fakeModel{})
	if err != nil {
		t.Fatal(err)
	}
	closes := 0
	if err := od.AddOnDemand(4, func() (Program, io.Closer, error) {
		return wholeProgram(4, T, od.progs[0].p.In["kv_k_0"]), countCloser{&closes}, nil
	}); err != nil {
		t.Fatal(err)
	}
	if od.Q() != 4 || !slices.Equal(od.Qs(), []int{1, 4}) {
		t.Fatalf("Q %d, Qs %v: the program on demand not counted", od.Q(), od.Qs())
	}
	tok := 0
	step := func(n int) {
		t.Helper()
		var emb [][]float32
		for range n {
			tok++
			emb = append(emb, []float32{float32(tok % 7)})
		}
		want, err := both.Step(emb)
		if err != nil {
			t.Fatal(err)
		}
		got, err := od.Step(emb)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("a step of %d at %d: %v, with both loaded %v", n, od.Pos(), got, want)
		}
	}
	for _, c := range []struct {
		n             int
		opens, closes int
	}{
		{4, 1, 0}, {1, 1, 0}, {3, 1, 0}, // a prompt of 8, its 5th token alone: still open
		{1, 1, 0}, {1, 1, 1}, {1, 1, 1}, // generating: closed after two
		{2, 2, 1}, {1, 2, 1}, {1, 2, 2}, // the next prompt: opened again, closed again
	} {
		step(c.n)
		if od.OnDemandOpens() != c.opens || closes != c.closes {
			t.Fatalf("after a step of %d at %d: opened %d times, closed %d; want %d and %d", c.n, od.Pos(), od.OnDemandOpens(), closes, c.opens, c.closes)
		}
	}
	if err := od.Close(); err != nil {
		t.Fatal(err)
	}
	if closes != 2 {
		t.Errorf("closed %d times after Close, the program was closed already", closes)
	}
}
