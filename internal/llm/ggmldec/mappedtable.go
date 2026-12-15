package ggmldec

import (
	"fmt"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/mapped"
)

// mappedTable is a table of the GGUF read by rows from the file mapped into memory: the rows'
// pages are read from the disk in parallel as they are touched (ReadAt on one handle of a file
// read them one after another on Windows: 16 rows of the n-gram table took 15-50 ms a token).
type mappedTable struct {
	b       []byte
	typ     gguf.Type
	width   int // values a row
	rowSize int
	rows    int
}

func newMappedTable(f *gguf.File, m *mapped.File, name string) (*mappedTable, error) {
	t, ok := f.Lookup(name)
	if !ok || len(t.Shape) != 2 {
		return nil, fmt.Errorf("ggmldec: no table %s", name)
	}
	off, _ := f.Offset(name)
	rs, ok := gguf.RowBytes(t.Type, t.Shape[1])
	if !ok {
		return nil, fmt.Errorf("ggmldec: %s: rows of %d %s", name, t.Shape[1], t.Type)
	}
	end := off + int64(rs)*int64(t.Shape[0])
	if end > int64(m.Len()) {
		return nil, fmt.Errorf("ggmldec: %s past the file's end", name)
	}
	return &mappedTable{b: m.Bytes()[off:end], typ: t.Type, width: t.Shape[1], rowSize: rs, rows: t.Shape[0]}, nil
}

// get reads the rows idx, dequantized, one after another into a slice of len(idx)*width.
func (t *mappedTable) get(idx []int32) ([]float32, error) {
	out := make([]float32, len(idx)*t.width)
	for _, r := range idx {
		if r < 0 || int(r) >= t.rows {
			return nil, fmt.Errorf("ggmldec: row %d of %d", r, t.rows)
		}
	}
	workers := min(len(idx), 32)
	var wg sync.WaitGroup
	errs := make([]error, workers)
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := w; i < len(idx); i += workers {
				off := int(idx[i]) * t.rowSize
				if err := gguf.Dequant(t.typ, t.b[off:off+t.rowSize], out[i*t.width:(i+1)*t.width]); err != nil {
					errs[w] = err
					return
				}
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
