package ggmldec

import (
	"fmt"
	"runtime"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// loadTensors makes a tensor on be of each of the file's tensors named and copies the file's
// bytes in unchanged, the buffer marked as weights.
func loadTensors(l *ggml.Lib, be ggml.Backend, f *gguf.File, names []string) (*ggml.Ctx, ggml.Buffer, map[string]ggml.Tensor, error) {
	return loadTensorsWith(l, func(c *ggml.Ctx) (ggml.Buffer, error) { return c.Alloc(be) }, f, names)
}

// loadTensorsWith is loadTensors with the buffer alloc gives (a buffer type's: ggml.Ctx.AllocIn).
func loadTensorsWith(l *ggml.Lib, alloc func(*ggml.Ctx) (ggml.Buffer, error), f *gguf.File, names []string) (*ggml.Ctx, ggml.Buffer, map[string]ggml.Tensor, error) {
	c, err := l.NewCtx(len(names)+1, 1)
	if err != nil {
		return nil, 0, nil, err
	}
	w := make(map[string]ggml.Tensor, len(names))
	for _, n := range names {
		t, _ := f.Lookup(n)
		ne := make([]int64, 4)
		for i := range ne {
			ne[i] = 1
		}
		for i, d := range t.Shape {
			ne[len(t.Shape)-1-i] = int64(d)
		}
		switch len(t.Shape) {
		case 1:
			w[n] = c.New1D(ggml.Type(t.Type), ne[0])
		case 2:
			w[n] = c.New2D(ggml.Type(t.Type), ne[0], ne[1])
		default:
			w[n] = c.New4D(ggml.Type(t.Type), ne[0], ne[1], ne[2], ne[3])
		}
	}
	buf, err := alloc(c)
	if err != nil {
		c.Free()
		return nil, 0, nil, err
	}
	l.MarkWeights(buf)
	for _, n := range names {
		b, err := f.Bytes(n)
		if err != nil {
			l.FreeBuffer(buf)
			c.Free()
			return nil, 0, nil, err
		}
		ggml.Set(l, w[n], b)
	}
	return c, buf, w, nil
}

// embedRows reads the tokens' rows of the file's token embedding (on the host: the table is
// Q6_K, its copy on the device the output layer's), the rows in parallel (2048 one by one took
// 25-65 ms).
func embedRows(f *gguf.File, hidden, vocab int, toks []int32) ([]float32, error) {
	return tableRows(f, "token_embd.weight", hidden, vocab, toks)
}

// tableRows reads the tokens' rows (of width values) of the file's table name on the host, the
// rows in parallel.
func tableRows(f *gguf.File, name string, hidden, vocab int, toks []int32) ([]float32, error) {
	out := make([]float32, hidden*len(toks))
	for _, t := range toks {
		if t < 0 || int(t) >= vocab {
			return nil, fmt.Errorf("ggmldec: token %d out of the vocabulary", t)
		}
	}
	workers := min(len(toks), runtime.GOMAXPROCS(0))
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := w; i < len(toks); i += workers {
				row, err := f.Float32Range(name, int(toks[i])*hidden, int(toks[i]+1)*hidden)
				if err != nil {
					errs[w] = err
					return
				}
				copy(out[i*hidden:], row)
			}
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// maskInf is f16 -inf, a masked position of an attention mask.
const maskInf = 0xfc00

// causalMask is n rows' mask over the cache positions [base, base+cols) (f16 0 or -inf): row i,
// at position start+i, sees positions [lo, start+i], and with window > 0 only the last window of
// them (llama.cpp's LLAMA_SWA_TYPE_STANDARD: masked when p - q >= window).
func causalMask(n, cols, base, start, lo, window int) []uint16 {
	m := make([]uint16, cols*n)
	for i := range n {
		p := start + i
		from := lo
		if window > 0 {
			from = max(from, p-window+1)
		}
		row := m[i*cols : (i+1)*cols]
		for j := range cols {
			if q := base + j; q < from || q > p {
				row[j] = maskInf
			}
		}
	}
	return m
}

// decMask is a decision model's mask of its full attention layers (llama.cpp's
// LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY): every one of the n rows from start sees all of them and the
// positions before, none past them.
func decMask(n, cols, start int) []uint16 {
	m := make([]uint16, cols*n)
	for i := range n {
		row := m[i*cols : (i+1)*cols]
		for j := start + n; j < cols; j++ {
			row[j] = maskInf
		}
	}
	return m
}
