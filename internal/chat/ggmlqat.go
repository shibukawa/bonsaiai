package chat

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"slices"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// refitQ4_0Grid quantizes the Q4_0 tensors of the GGUF out again from those of the BF16 GGUF
// bf16 (llama.cpp's converter's, which llama-quantize made out from) onto q4_0's grid, each
// block's scale fit (ggml.QuantizeQ4_0Grid): the recipe's qualcomm.ggml.qat, for a checkpoint
// trained on that grid. The blocks are the same size, so they are written in place. It returns
// the tensors rewritten and their squared error relative to the values'.
func refitQ4_0Grid(bf16, out string, log io.Writer) (int, float64, error) {
	src, err := gguf.Open(bf16)
	if err != nil {
		return 0, 0, err
	}
	defer src.Close()
	dst, err := gguf.Open(out)
	if err != nil {
		return 0, 0, err
	}
	var names []string
	for _, n := range dst.Names() {
		if t, _ := dst.Lookup(n); t.Type == gguf.Q4_0 {
			names = append(names, n)
		}
	}
	type span struct{ src, dst int64 }
	spans := map[string]span{}
	for _, n := range names {
		t, _ := dst.Lookup(n)
		s, ok := src.Lookup(n)
		if !ok || s.Type != gguf.BF16 || !slices.Equal(s.Shape, t.Shape) {
			dst.Close()
			return 0, 0, fmt.Errorf("chat: %s: %s is not BF16 of shape %v in %s", out, n, t.Shape, bf16)
		}
		so, _ := src.Offset(n)
		do, _ := dst.Offset(n)
		spans[n] = span{so, do}
	}
	dst.Close()
	sf, err := os.Open(bf16)
	if err != nil {
		return 0, 0, err
	}
	defer sf.Close()
	df, err := os.OpenFile(out, os.O_RDWR, 0)
	if err != nil {
		return 0, 0, err
	}
	var errSq, sumSq float64
	for _, n := range names {
		t, _ := src.Lookup(n)
		e, s, err := refitTensor(sf, df, spans[n].src, spans[n].dst, t.Len()/32)
		if err != nil {
			df.Close()
			return 0, 0, fmt.Errorf("chat: refitting %s: %w", n, err)
		}
		errSq, sumSq = errSq+e, sumSq+s
	}
	if err := df.Close(); err != nil {
		return 0, 0, err
	}
	rel := 0.0
	if sumSq > 0 {
		rel = errSq / sumSq
	}
	fmt.Fprintf(log, "q4_0's grid: %d tensors quantized again, squared error %.2e of the values'\n", len(names), rel)
	return len(names), rel, nil
}

// refitTensor quantizes blocks blocks of BF16 values at sOff of sf into Q4_0 at dOff of df,
// in chunks over the CPUs. It returns the squared error and the values' sum of squares.
func refitTensor(sf, df *os.File, sOff, dOff int64, blocks int) (float64, float64, error) {
	const chunk = 1 << 16 // blocks
	workers := runtime.NumCPU()
	var (
		mu        sync.Mutex
		wg        sync.WaitGroup
		errSq, ss float64
		firstErr  error
		next      int
		take      = func() (int, bool) {
			mu.Lock()
			defer mu.Unlock()
			if next >= blocks || firstErr != nil {
				return 0, false
			}
			c := next
			next += chunk
			return c, true
		}
	)
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			raw := make([]byte, chunk*64)
			x := make([]float32, chunk*32)
			q := make([]byte, chunk*ggml.BlockQ4_0)
			for {
				c, ok := take()
				if !ok {
					return
				}
				nb := min(chunk, blocks-c)
				r, xs, qs := raw[:nb*64], x[:nb*32], q[:nb*ggml.BlockQ4_0]
				_, err := sf.ReadAt(r, sOff+int64(c)*64)
				var e, s float64
				if err == nil {
					for i := range xs {
						v := math.Float32frombits(uint32(binary.LittleEndian.Uint16(r[2*i:])) << 16)
						xs[i] = v
						s += float64(v) * float64(v)
					}
					e = ggml.QuantizeQ4_0Grid(xs, qs)
					_, err = df.WriteAt(qs, dOff+int64(c)*ggml.BlockQ4_0)
				}
				mu.Lock()
				errSq, ss = errSq+e, ss+s
				if err != nil && firstErr == nil {
					firstErr = err
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	return errSq, ss, firstErr
}
