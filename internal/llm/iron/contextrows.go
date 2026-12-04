package iron

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// ContextRowsBuffer is the device buffer of a call's rows the host computes per token from the
// token and the ones before it (tools/amd/iron_qwen4.py's NGRAM: Qwen4's n-gram embedding, the
// rows of a table the host keeps, llm.ContextRows), prefill_chunk rows of bf16, row r the
// call's token r's. The host writes them before each call (fillContextRows), from the tokens of
// the positions before the call as the calls ran them (or as History gives them).
const ContextRowsBuffer = "bonsaiai_ngram_rows"

// contextBack is the tokens before a position a row reads at most (Qwen4's: 2).
const contextBack = 8

type contextTable struct {
	rows  llm.ContextRows
	arg   string // the argument (bank) the buffer is in
	off   int    // the buffer's offset in it
	width int    // a row's values
	slots int    // the buffer's rows
	row   []float32
}

// ReadsContextRows reports whether the export reads rows the host computes from the tokens
// (ContextRowsBuffer), which SetContextRows gives.
func (m *Model) ReadsContextRows() bool {
	_, ok := m.contextBuffer()
	return ok
}

func (m *Model) contextBuffer() (string, bool) {
	for n := range m.decode.m.Buffers {
		if n == ContextRowsBuffer || strings.HasSuffix(n, "."+ContextRowsBuffer) {
			return n, true
		}
	}
	return "", false
}

// SetContextRows gives the rows the export reads of each token (ReadsContextRows), width values a
// row: Qwen4's n-gram embedding's table (qwen4.Config.OpenContextRows). The model closes it.
func (m *Model) SetContextRows(rows llm.ContextRows, width int) error {
	name, ok := m.contextBuffer()
	if !ok {
		return errors.New("iron: the export reads no rows computed from the tokens")
	}
	p := m.decode.m.Buffers[name]
	C := m.Manifest.Config.PrefillChunk
	if width <= 0 || p.Bytes != C*width*2 {
		return fmt.Errorf("iron: rows of %d values for buffer %s of %d bytes (%d rows)", width, name, p.Bytes, C)
	}
	if m.ctxRows != nil {
		m.ctxRows.rows.Close()
	}
	m.ctxRows = &contextTable{rows: rows, arg: p.Argument, off: p.Offset, width: width, slots: C}
	m.history = make([]int32, m.Manifest.Config.MaxSeqLen)
	m.known = 0
	return nil
}

func (m *Model) closeContextRows() {
	if m.ctxRows != nil {
		m.ctxRows.rows.Close()
		m.ctxRows = nil
	}
}

// fillContextRows writes the rows of ids, a call's tokens from position start, into the
// buffer, and records them as the tokens of their positions. The tokens of the positions before
// start are those the calls ran (rewinding keeps them: a position's token is the last one run
// there), or History's when the model does not know them (rows imported, ImportRows).
func (m *Model) fillContextRows(ids []int32, start int) error {
	t := m.ctxRows
	if t == nil {
		if _, ok := m.contextBuffer(); ok {
			return errors.New("iron: the export reads rows computed from the tokens (an n-gram table): none given (SetContextRows)")
		}
		return nil
	}
	if len(ids) > t.slots {
		return fmt.Errorf("iron: %d tokens for %d rows of %s", len(ids), t.slots, ContextRowsBuffer)
	}
	if start > m.known {
		if m.History != nil {
			if h := m.History(); len(h) >= start {
				copy(m.history[:start], h[:start])
				m.known = start
			}
		}
		if start > m.known {
			return fmt.Errorf("iron: the tokens before position %d are not known (History), which its n-gram rows read", start)
		}
	}
	copy(m.history[start:], ids)
	m.known = start + len(ids)
	buf := m.buffer(m.decode, t.arg)
	dst := buf.Bytes()[t.off:]
	rb := 2 * t.width
	write := func(r int, row []float32) ([]float32, error) {
		p := start + r
		row = t.rows.Row(row[:0], m.history[max(0, p+1-contextBack):p+1])
		if len(row) != t.width {
			return row, fmt.Errorf("iron: a row of %d values, the buffer's of %d", len(row), t.width)
		}
		d := dst[r*rb : (r+1)*rb]
		for j, v := range row {
			binary.LittleEndian.PutUint16(d[2*j:], bf16(v))
		}
		return row, nil
	}
	if len(ids) == 1 {
		var err error
		if t.row, err = write(0, t.row); err != nil {
			return err
		}
	} else {
		// a prompt chunk's rows in parallel: a token's 16 rows are random reads of the mapped table,
		// page faults from the disk where the page cache does not hold them
		idx := make([]int, len(ids))
		for i := range idx {
			idx[i] = i
		}
		err := syncx.ForEachAll(context.Background(), contextReaders, idx, func(_ context.Context, r int) error {
			_, err := write(r, make([]float32, 0, t.width))
			return err
		})
		if err != nil {
			return err
		}
	}
	return buf.SyncToDevice(t.off, len(ids)*rb)
}

// contextReaders is the goroutines that compute a prompt chunk's rows of ContextRowsBuffer.
const contextReaders = 8
