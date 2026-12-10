package dflash2

import (
	"container/heap"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// Selector is the drafter's candidate selector (CandidateSelector) on the host: the codebooks
// of predecessors A and successors B (vocab x rank, bf16, mapped from the checkpoint). The
// program gives each draft row's top_k candidates' logits (the target's output layer) and the
// row's projection p (hidden_projection); a candidate c after a predecessor t scores
//
//	unary(c) + sum_r A[t][r] p[r] B[c][r]
//
// (build_lattice; the first row's predecessor is the anchor). Greedy drafts are the path that
// takes the best candidate after the one before (sample_path with greedy_mask).
type Selector struct {
	Rank, TopK int
	pred, succ []byte
	vocab      int
	f          *safetensors.File
}

// OpenSelector maps the codebooks of the drafter's checkpoint path.
func OpenSelector(path string, c *Config) (*Selector, error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, err
	}
	if err := f.MapFile(); err != nil {
		f.Close()
		return nil, err
	}
	s := &Selector{Rank: c.DFlash.SelectorRank, TopK: c.DFlash.SelectorTopK, vocab: c.VocabSize, f: f}
	for _, n := range []struct {
		name string
		dst  *[]byte
	}{{"candidate_selector.predecessor_codebook", &s.pred}, {"candidate_selector.successor_codebook", &s.succ}} {
		t, ok := f.Lookup(n.name)
		if !ok || t.DType != "BF16" || len(t.Shape) != 2 || t.Shape[0] != c.VocabSize || t.Shape[1] != s.Rank {
			f.Close()
			return nil, fmt.Errorf("dflash2: %s: no bf16 tensor of (%d, %d)", n.name, c.VocabSize, s.Rank)
		}
		if *n.dst, err = f.Map(n.name); err != nil {
			f.Close()
			return nil, err
		}
	}
	return s, nil
}

// Close unmaps the codebooks.
func (s *Selector) Close() error { return s.f.Close() }

func (s *Selector) row(book []byte, id int32, dst []float32) {
	b := book[2*int(id)*s.Rank : 2*(int(id)+1)*s.Rank]
	for r := range dst {
		dst[r] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*r:])) << 16)
	}
}

// TopK is the k largest of logits, best first: their indices and values.
func TopK(logits []float32, k int) ([]int32, []float32) {
	h := &minHeap{}
	for i, v := range logits {
		if h.Len() < k {
			heap.Push(h, cand{int32(i), v})
		} else if v > (*h)[0].v {
			(*h)[0] = cand{int32(i), v}
			heap.Fix(h, 0)
		}
	}
	ids, vals := make([]int32, h.Len()), make([]float32, h.Len())
	for i := h.Len() - 1; i >= 0; i-- {
		c := heap.Pop(h).(cand)
		ids[i], vals[i] = c.id, c.v
	}
	return ids, vals
}

type cand struct {
	id int32
	v  float32
}

type minHeap []cand

func (h minHeap) Len() int           { return len(h) }
func (h minHeap) Less(i, j int) bool { return h[i].v < h[j].v || h[i].v == h[j].v && h[i].id > h[j].id }
func (h minHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *minHeap) Push(x any)        { *h = append(*h, x.(cand)) }
func (h *minHeap) Pop() any {
	old := *h
	c := old[len(old)-1]
	*h = old[:len(old)-1]
	return c
}

// Walk is the greedy path through the rows' candidates (token ids, best unary first) after
// anchor: for each row, the candidate whose score after the row before's choice is the largest.
// unary are the candidates' logits, proj the rows' projections (rank each).
func (s *Selector) Walk(anchor int32, cands [][]int32, unary [][]float32, proj [][]float32) []int32 {
	a, bv := make([]float32, s.Rank), make([]float32, s.Rank)
	pred := anchor
	out := make([]int32, len(cands))
	for e := range cands {
		s.row(s.pred, pred, a)
		for r := range a {
			a[r] *= proj[e][r]
		}
		best, bestScore := 0, float32(math.Inf(-1))
		for ci, id := range cands[e] {
			s.row(s.succ, id, bv)
			var dot float32
			for r := range a {
				dot += a[r] * bv[r]
			}
			if sc := unary[e][ci] + dot; sc > bestScore {
				best, bestScore = ci, sc
			}
		}
		out[e] = cands[e][best]
		pred = out[e]
	}
	return out
}
