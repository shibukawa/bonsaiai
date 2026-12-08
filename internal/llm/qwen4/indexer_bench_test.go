package qwen4

import (
	"math/rand/v2"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// The host's indexer choosing a query's positions at 31K tokens, Qwen4-35B-A3B's sizes (7853
// groups, 4 heads of 128): 2.6 ms on an M2, a layer of a token.
func BenchmarkChoose31K(b *testing.B) {
	c, err := ParseConfig(releaseConfig(b))
	if err != nil {
		b.Fatal(err)
	}
	w := make([]float32, c.IndexerHeadDim)
	x := newHostIndexer(c, w)
	n := 31413
	keys := make([]float32, n*c.IndexerHeadDim)
	for i := range keys {
		keys[i] = float32(rand.NormFloat64())
	}
	kb := make([]byte, 2*len(keys))
	vecops.F32ToF16(kb, keys)
	x.Update(func(p int) []byte { return kb[2*p*c.IndexerHeadDim : 2*(p+1)*c.IndexerHeadDim] }, 0, n)
	q := make([]float32, c.IndexerHeads*c.IndexerHeadDim)
	for i := range q {
		q[i] = float32(rand.NormFloat64())
	}
	qb := make([]byte, 2*len(q))
	vecops.F32ToF16(qb, q)
	keep := make([]bool, n)
	for b.Loop() {
		x.Choose(qb, n, keep)
	}
}
