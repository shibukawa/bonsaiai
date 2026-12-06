// Package staticembed runs a static embedding model, Sentence Transformers' StaticEmbedding (as
// hotchpotch/bekko-static-embedding-v1): no layers, only a table of a vector per token. A text's
// embedding is the mean of its tokens' rows, cut to the first dimensions the model was trained to
// keep (Matryoshka) and scaled to length 1. It runs on the CPU: a text of a hundred tokens is a
// hundred rows added (vecops.AddF16, AVX2 and NEON), microseconds, which waking an NPU would
// cost more than. The table is mapped from the checkpoint, not read: only the pages of the
// tokens met are in memory.
package staticembed

import (
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/chatwire"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// TableName is the tensor of the token vectors in the checkpoint (StaticEmbedding's
// model.safetensors): F16 (vocabulary, dimensions).
const TableName = "embedding.weight"

var (
	// ErrTooLong is returned for a text over MaxTokens when it is not to be truncated.
	ErrTooLong = chatwire.ErrTooLong
	// ErrEmpty is returned for a text with no tokens.
	ErrEmpty = chatwire.ErrEmpty
	// ErrClosed is returned after Close.
	ErrClosed = chatwire.ErrClosed
)

// Model is a static embedding model loaded. Its methods may be called at once from several
// goroutines.
type Model struct {
	Tok *tokenizer.WordPiece

	mu     sync.RWMutex // Close waits for the texts being embedded
	file   *safetensors.File
	table  []byte // the rows, width F16 values each
	rows   int
	width  int
	dim    int
	maxTok int
}

// Load opens a model: its tokenizer.json (WordPiece) and its model.safetensors. dim is the
// length of the embeddings, at most the table's (0: the table's); the model is trained for some
// (bekko-static-embedding-v1: 32, 64, 128, 256, 512 and 1024), and others work less well.
func Load(tokenizerPath, weightsPath string, dim int) (*Model, error) {
	tok, err := tokenizer.LoadWordPiece(tokenizerPath)
	if err != nil {
		return nil, err
	}
	f, err := safetensors.Open(weightsPath)
	if err != nil {
		return nil, err
	}
	t, ok := f.Lookup(TableName)
	switch {
	case !ok:
		f.Close()
		return nil, fmt.Errorf("staticembed: %s has no %s", weightsPath, TableName)
	case t.DType != "F16" || len(t.Shape) != 2:
		f.Close()
		return nil, fmt.Errorf("staticembed: %s is %s %v, not F16 (vocabulary, dimensions)", TableName, t.DType, t.Shape)
	case t.Shape[0] < tok.VocabSize():
		f.Close()
		return nil, fmt.Errorf("staticembed: %d rows for a vocabulary of %d", t.Shape[0], tok.VocabSize())
	}
	m := &Model{Tok: tok, file: f, rows: t.Shape[0], width: t.Shape[1], dim: dim, maxTok: tok.MaxTokens}
	if m.dim == 0 {
		m.dim = m.width
	}
	if m.dim < 1 || m.dim > m.width {
		f.Close()
		return nil, fmt.Errorf("staticembed: %d dimensions asked of a table of %d", dim, m.width)
	}
	if m.maxTok <= 0 {
		m.maxTok = math.MaxInt32
	}
	if m.table, err = f.Map(TableName); err != nil {
		f.Close()
		return nil, err
	}
	return m, nil
}

// Dim is the length of an embedding.
func (m *Model) Dim() int { return m.dim }

// MaxTokens is the most tokens of a text: the tokenizer's truncation.
func (m *Model) MaxTokens() int { return m.maxTok }

// Embedding is the embedding of one text.
type Embedding struct {
	Vector    []float32 // length 1
	Tokens    int       // tokens read
	Truncated bool      // the text was cut to MaxTokens
	Time      time.Duration
}

// Embed returns the embedding of text. A text over MaxTokens is cut there when truncate is set,
// and an error otherwise.
func (m *Model) Embed(text string, truncate bool) (Embedding, error) {
	t0 := time.Now()
	var r Embedding
	ids := m.Tok.Encode(text)
	if len(ids) > m.maxTok {
		if !truncate {
			return r, fmt.Errorf("%w: %d tokens, at most %d", ErrTooLong, len(ids), m.maxTok)
		}
		ids, r.Truncated = ids[:m.maxTok], true
	}
	if len(ids) == 0 {
		return r, ErrEmpty
	}
	v, err := m.Mean(ids)
	if err != nil {
		return r, err
	}
	normalize(v)
	r.Vector, r.Tokens, r.Time = v, len(ids), time.Since(t0)
	return r, nil
}

// Mean is the mean of the rows of ids, cut to Dim, not scaled.
func (m *Model) Mean(ids []int32) ([]float32, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.table == nil {
		return nil, ErrClosed
	}
	acc := make([]float32, m.dim)
	stride := 2 * m.width
	for _, id := range ids {
		if id < 0 || int(id) >= m.rows {
			return nil, fmt.Errorf("staticembed: token %d of a table of %d rows", id, m.rows)
		}
		off := int(id) * stride
		vecops.AddF16(acc, m.table[off:off+2*m.dim])
	}
	inv := 1 / float32(len(ids))
	for i := range acc {
		acc[i] *= inv
	}
	return acc, nil
}

// normalize scales v to length 1 (a zero vector stays zero), as Sentence Transformers'
// normalize_embeddings does.
func normalize(v []float32) {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	if s == 0 {
		return
	}
	inv := 1 / math.Sqrt(s)
	for i, x := range v {
		v[i] = float32(float64(x) * inv)
	}
}

// Close releases the model; it waits for the texts being embedded, and the texts after it fail
// with ErrClosed.
func (m *Model) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.file == nil {
		return nil
	}
	m.table = nil
	err := m.file.Close()
	m.file = nil
	return err
}
