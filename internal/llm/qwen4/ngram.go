package qwen4

import (
	"fmt"
	"math"
)

// NGram is how a token's rows of the n-gram embedding table are found
// (Qwen4MoeTextNGramEmbedding): for each n from 2 to ngram_size, the token and the n-1 before
// it, each times a multiplier of its place, XORed together, and the result modulo heads_per_ngram
// primes, each the row of a head's part of the table. The heads' rows, ngram_heads of
// ple_embed_dim / ngram_heads values, make the token's embedding.
//
// The tokens before are those since the last end of text token (eos_token_id), the others are
// that token itself, as before the first token.
type NGram struct {
	Size        int     // ngram_size
	PerN        int     // heads_per_ngram
	EOS         int64   // eos_token_id
	Multipliers []int64 // a place's multiplier, Size of them (the token's first)
	Sizes       []int64 // a head's rows, (Size-1)*PerN of them
	Offsets     []int64 // a head's first row in the table
	TableRows   int64   // the table's rows: the heads' padded to make_ngram_vocab_size_divisible_by
}

const (
	splitmixGamma = 0x9E3779B97F4A7C15
	splitmixM1    = 0xBF58476D1CE4E5B9
	splitmixM2    = 0x94D049BB133111EB
	prime1        = 10007
)

func splitmix64(v uint64) uint64 {
	v += splitmixGamma
	v = (v ^ v>>30) * splitmixM1
	v = (v ^ v>>27) * splitmixM2
	return v ^ v>>31
}

// NGram is the config's n-gram embedding at its layer (ple_layer_ids' first, the table's
// index 0 among them), as the modeling code computes its buffers: the multipliers odd numbers
// from a splitmix64 of the seed, the heads' sizes the primes from ngram_vocab_size_base on.
func (c *Config) NGram() (*NGram, error) {
	if c.NGramLayer() < 0 {
		return nil, fmt.Errorf("qwen4: no n-gram embedding (ple_layer_ids)")
	}
	const pleIndex = 0
	g := &NGram{Size: c.NGramSize, PerN: c.HeadsPerNGram, EOS: int64(c.EOSTokenID)}
	// _build_layer_multipliers
	multMax := uint64(math.MaxInt64) / uint64(max(c.VocabSize, 1))
	half := max(1, multMax/2)
	base := uint64(*c.Seed) + prime1*pleIndex
	for i := range c.NGramSize {
		v := base + splitmixGamma*uint64(i+1)
		g.Multipliers = append(g.Multipliers, int64(2*(splitmix64(v)%half)+1))
	}
	// the heads' primes: head h's is the (index*heads + h + 1)th prime from base on
	heads := c.NGramHeads()
	p := c.NGramVocabBase - 1
	for range pleIndex * heads {
		p = nextPrime(p)
	}
	var total int64
	for range heads {
		p = nextPrime(p)
		g.Sizes = append(g.Sizes, p)
		g.Offsets = append(g.Offsets, total)
		total += p
	}
	d := c.NGramVocabDivisor
	g.TableRows = (total + d - 1) / d * d
	return g, nil
}

// nextPrime is the least prime above n.
func nextPrime(n int64) int64 {
	for n++; !isPrime(n); n++ {
	}
	return n
}

func isPrime(n int64) bool {
	if n < 2 {
		return false
	}
	if n%2 == 0 {
		return n == 2
	}
	for d := int64(3); d*d <= n; d += 2 {
		if n%d == 0 {
			return false
		}
	}
	return true
}

// Heads is the number of heads, a token's rows.
func (g *NGram) Heads() int { return len(g.Sizes) }

// NGramContext is the tokens before the next one that its n-grams read, the host's state between
// steps (the cache's n-gram context): Size-1 tokens, the latest first.
type NGramContext []int64

// NewContext is the context before the first token: end of text tokens.
func (g *NGram) NewContext() NGramContext {
	ctx := make(NGramContext, g.Size-1)
	for i := range ctx {
		ctx[i] = g.EOS
	}
	return ctx
}

// Rows writes into rows (Heads of them) the table's rows of the token tok after ctx, and moves ctx
// on past tok. The tokens before tok it reads are those after the last end of text token before
// tok: _shift_right_ignore_eos's, which puts that token in place of the others.
func (g *NGram) Rows(ctx NGramContext, tok int64, rows []int64) {
	// the tokens back from tok, the end of text token from one on (and past it)
	var back [8]int64
	shifted := back[:g.Size]
	if g.Size > len(back) {
		shifted = make([]int64, g.Size)
	}
	shifted[0] = tok
	ended := false
	for s := 1; s < g.Size; s++ {
		t := ctx[s-1]
		if ended {
			t = g.EOS
		}
		ended = ended || t == g.EOS
		shifted[s] = t
	}
	h := 0
	for n := 2; n <= g.Size; n++ {
		mixed := shifted[0] * g.Multipliers[0]
		for k := 1; k < n; k++ {
			mixed ^= shifted[k] * g.Multipliers[k]
		}
		for range g.PerN {
			r := mixed % g.Sizes[h] // torch.remainder: the divisor's sign
			if r < 0 {
				r += g.Sizes[h]
			}
			rows[h] = r + g.Offsets[h]
			h++
		}
	}
	copy(ctx[1:], ctx[:len(ctx)-1])
	ctx[0] = tok
}
