package iron

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"strings"
)

// kvCache is one layer's keys or values: (max_seq_len, groups, head_dim), a row per position.
type kvCache struct {
	name string
	p    Placement
	row  int // bytes per position
}

// caches lists the KV caches, by name: the buffers whose name holds ".cache.". Every version
// places them alike (one arena); Open checks it.
func (m *Model) caches() ([]kvCache, error) {
	if m.kv != nil {
		return m.kv, nil
	}
	L := m.Manifest.Config.MaxSeqLen
	var out []kvCache
	joined := map[string]*kvJoin{}
	// by name over every version (a decode step on one array of keys and values, joinKV's, does
	// not name the keys and values a prompt chunk writes): placed alike where several name it
	placed := map[string]Placement{}
	for _, v := range []*version{m.decode, m.prompt, m.placed, m.verify} {
		if v == nil {
			continue
		}
		for name, p := range v.m.Buffers {
			if !strings.Contains(name, ".cache.") || strings.HasPrefix(name, "mtp.") {
				// (the MTP layer's cache is by its own positions, from where it began drafting
				// (mtp.go): not the sequence's state)
				continue
			}
			if q, ok := placed[name]; ok && q != p {
				return nil, fmt.Errorf("iron: cache %s is placed differently by a prompt chunk", name)
			}
			if _, ok := placed[name]; !ok && v == m.verify {
				// the check of drafts' own scratch (tools/amd/iron_verify.py's rows_o: the rows
				// it attends, 3 positions), not a cache of the sequence, which the decode step
				// or a prompt chunk has too. Taken for one, ExportRows read past its buffer
				// (Qwen3.5-0.8B and 2B: the prompt store kept nothing)
				continue
			}
			placed[name] = p
		}
	}
	for name, p := range placed {
		prefix, isKV := strings.CutSuffix(name, ".kv")
		if isKV {
			_, _, win := m.gptossWindowLayer(prefix)
			isKV = win || has(placed, prefix+".keys")
		}
		if isKV {
			// the decode step's own copy of the layer's keys and values (joinKV): not a cache
			// of the sequence's state, which keys and values hold. A kv without them is the
			// layer's one cache, a row its keys then its values, which a prompt chunk reads too
			// (tools/amd/iron_joinedkv.py: LFM3 from 2026-12-20): an ordinary cache below
			j := &kvJoin{}
			j.kv = kvCache{name: name, p: p}
			joined[prefix] = j
			continue
		}
		rows := L
		if r, ok := m.Manifest.CacheRows[name]; ok && r > 0 {
			rows = r
		}
		if p.Bytes%rows != 0 {
			return nil, fmt.Errorf("iron: cache %s of %d bytes is no whole rows of %d positions", name, p.Bytes, rows)
		}
		out = append(out, kvCache{name, p, p.Bytes / rows})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].name < out[j].name })
	m.joins = nil
	for prefix, j := range joined {
		if layer, row, ok := m.gptossWindowLayer(prefix); ok {
			// a sliding layer whose keys and values the host keeps (gptosswin.go): kv is the
			// ring of its window, filled from them and split into them
			j.win, j.layer, j.keys.row = true, layer, row
			j.kv.row = 2 * row
			rows := j.kv.p.Bytes / j.kv.row
			if j.kv.p.Bytes%j.kv.row != 0 || m.Manifest.CacheRows[j.kv.name] != rows {
				return nil, fmt.Errorf("iron: %s.kv is no ring of rows of %d bytes", prefix, j.kv.row)
			}
			j.ring = rows
			m.rings = true
			m.joins = append(m.joins, *j)
			continue
		}
		for _, c := range out {
			switch c.name {
			case prefix + ".keys":
				j.keys = c
			case prefix + ".values":
				j.values = c
			}
		}
		if j.keys.row == 0 || j.keys.row != j.values.row || j.kv.p.Bytes%(2*j.keys.row) != 0 {
			return nil, fmt.Errorf("iron: %s.kv is no rows of its keys and values", prefix)
		}
		j.kv.row = 2 * j.keys.row
		if rows := j.kv.p.Bytes / j.kv.row; rows < j.keys.p.Bytes/j.keys.row {
			// fewer rows than the keys: a ring of the last positions, which the manifest says
			if m.Manifest.CacheRows[j.kv.name] != rows {
				return nil, fmt.Errorf("iron: %s.kv is no rows of its keys and values", prefix)
			}
			j.ring = rows
			m.rings = true
		}
		m.joins = append(m.joins, *j)
	}
	m.kv = out
	return out, nil
}

// kvJoin is a layer's keys and values, and the decode step's array of both (kv: a row the
// position's keys then its values, which tools/amd/iron_gptoss_layer.py's attention reads a
// group's key and value of together). A prompt chunk writes keys and values, a decode step kv:
// joinKV copies a chunk's rows into kv after it, splitKV a decode step's rows back before
// anything reads keys and values (a prompt chunk, ExportRows).
//
// A sliding layer's kv is a ring of its window's rows (ring: position p's row is p % ring), the
// whole of what its attention reads, in any order. It holds the positions before m.ringAt:
// ringsTo fills it again from the keys and values where a decode step is at another position (a
// sequence gone back, another one), and stepAt splits the steps' rows before the ring takes
// their place.
type kvJoin struct {
	kv, keys, values kvCache
	ring             int
	// win: the host keeps the layer's keys and values (gptossWinStore of layer; keys and values
	// name no buffer, keys.row their row's bytes)
	win   bool
	layer int
}

// slot is the row of position p in kv.
func (j *kvJoin) slot(p int) int {
	if j.ring > 0 {
		return p % j.ring
	}
	return p
}

// joinRows copies positions [lo, to) of keys and values (rows of r bytes by position) into kv.
func (j *kvJoin) joinRows(kv, keys, values []byte, lo, to int) {
	r := j.keys.row
	for p := lo; p < to; p++ {
		s := j.slot(p)
		copy(kv[2*s*r:(2*s+1)*r], keys[p*r:(p+1)*r])
		copy(kv[(2*s+1)*r:(2*s+2)*r], values[p*r:(p+1)*r])
	}
}

// splitRows copies positions [lo, to) of kv back into keys and values.
func (j *kvJoin) splitRows(kv, keys, values []byte, lo, to int) {
	r := j.keys.row
	for p := lo; p < to; p++ {
		s := j.slot(p)
		copy(keys[p*r:(p+1)*r], kv[2*s*r:(2*s+1)*r])
		copy(values[p*r:(p+1)*r], kv[(2*s+1)*r:(2*s+2)*r])
	}
}

// joinKV copies positions [from, to) of every joined layer's keys and values into its kv; a
// ring takes all it holds before to (the keys and values hold them: the callers split first).
func (m *Model) joinKV(from, to int) error {
	if _, err := m.caches(); err != nil || len(m.joins) == 0 {
		return err
	}
	if err := m.join(from, to, false); err != nil {
		return err
	}
	m.ringAt = to
	return nil
}

func (m *Model) join(from, to int, ringsOnly bool) error {
	for i := range m.joins {
		j := &m.joins[i]
		lo := from
		if j.ring > 0 {
			lo = max(to-j.ring, 0)
		} else if ringsOnly {
			continue
		}
		if to <= lo {
			continue
		}
		if j.win {
			jb, r := m.buffer(m.decode, j.kv.p.Argument), j.keys.row
			st, kv := m.winStore(j.layer, r), jb.Bytes()[j.kv.p.Offset:]
			for p := lo; p < to; p++ {
				s := j.slot(p)
				st.get(p, kv[2*s*r:(2*s+1)*r], kv[(2*s+1)*r:(2*s+2)*r])
			}
			if err := jb.SyncToDevice(j.kv.p.Offset, j.kv.p.Bytes); err != nil {
				return err
			}
			continue
		}
		kb, vb, jb := m.buffer(m.decode, j.keys.p.Argument), m.buffer(m.decode, j.values.p.Argument), m.buffer(m.decode, j.kv.p.Argument)
		r := j.keys.row
		if err := kb.SyncFromDevice(j.keys.p.Offset+lo*r, (to-lo)*r); err != nil {
			return err
		}
		if err := vb.SyncFromDevice(j.values.p.Offset+lo*r, (to-lo)*r); err != nil {
			return err
		}
		j.joinRows(jb.Bytes()[j.kv.p.Offset:], kb.Bytes()[j.keys.p.Offset:], vb.Bytes()[j.values.p.Offset:], lo, to)
		off, n := j.kv.p.Offset+2*lo*r, 2*(to-lo)*r
		if j.ring > 0 {
			off, n = j.kv.p.Offset, j.kv.p.Bytes
		}
		if err := jb.SyncToDevice(off, n); err != nil {
			return err
		}
	}
	return nil
}

// ringsTo makes the rings hold the positions before position, where a decode step is about to
// run: nothing to do after the step or the chunk before it; else the steps' rows are split and
// the rings filled from the keys and values.
func (m *Model) ringsTo(position int) error {
	if _, err := m.caches(); err != nil || !m.rings || m.ringAt == position {
		return err
	}
	if err := m.splitKV(); err != nil {
		return err
	}
	if err := m.join(position, position, true); err != nil {
		return err
	}
	m.ringAt = position
	return nil
}

// splitKV copies the rows the decode steps wrote (m.stepped) from every kv back into its keys
// and values.
func (m *Model) splitKV() error {
	from, to := m.stepped[0], m.stepped[1]
	m.stepped = [2]int{}
	if _, err := m.caches(); err != nil || len(m.joins) == 0 || to <= from {
		return err
	}
	for i := range m.joins {
		j := &m.joins[i]
		lo := from
		off, n := j.kv.p.Offset+2*from*j.keys.row, 2*(to-from)*j.keys.row
		if j.ring > 0 {
			lo = max(from, to-j.ring) // (stepAt splits before more steps than its rows)
			off, n = j.kv.p.Offset, j.kv.p.Bytes
		}
		if j.win {
			jb, r := m.buffer(m.decode, j.kv.p.Argument), j.keys.row
			if err := jb.SyncFromDevice(off, n); err != nil {
				return err
			}
			st, kv := m.winStore(j.layer, r), jb.Bytes()[j.kv.p.Offset:]
			for p := lo; p < to; p++ {
				s := j.slot(p)
				st.put(p, kv[2*s*r:(2*s+1)*r], kv[(2*s+1)*r:(2*s+2)*r])
			}
			continue
		}
		kb, vb, jb := m.buffer(m.decode, j.keys.p.Argument), m.buffer(m.decode, j.values.p.Argument), m.buffer(m.decode, j.kv.p.Argument)
		r := j.keys.row
		if err := jb.SyncFromDevice(off, n); err != nil {
			return err
		}
		j.splitRows(jb.Bytes()[j.kv.p.Offset:], kb.Bytes()[j.keys.p.Offset:], vb.Bytes()[j.values.p.Offset:], lo, to)
		if err := kb.SyncToDevice(j.keys.p.Offset+lo*r, (to-lo)*r); err != nil {
			return err
		}
		if err := vb.SyncToDevice(j.values.p.Offset+lo*r, (to-lo)*r); err != nil {
			return err
		}
	}
	return nil
}

// stepAt notes that a decode step wrote position's row of the joined layers' kv, and splits
// the steps' rows once they are as many as a ring holds.
func (m *Model) stepAt(position int) error {
	if m.stepped[1] <= m.stepped[0] {
		m.stepped = [2]int{position, position + 1}
	} else {
		m.stepped[0], m.stepped[1] = min(m.stepped[0], position), max(m.stepped[1], position+1)
	}
	m.ringAt = position + 1
	if !m.rings {
		return nil
	}
	for _, j := range m.joins {
		if j.ring > 0 && m.stepped[1]-m.stepped[0] >= j.ring {
			return m.splitKV()
		}
	}
	return nil
}

// RowBytes is the bytes of the KV caches' rows of one position.
func (m *Model) RowBytes() int {
	cs, err := m.caches()
	if err != nil {
		return 0
	}
	n := 0
	for _, c := range cs {
		n += c.row
	}
	// the rows the host keeps: the sparse attention's (qsakv.go), gpt-oss's full layers'
	// (gptossattn.go) and sliding layers' (gptosswin.go)
	return n + m.qsaRowBytes() + m.gptossRowBytes() + m.gptossWinRowBytes()
}

// RowFormat returns the common element dtype ("bf16" or "f16") and a guaranteed power-of-two head
// alignment across exported KV caches, or ("", 0) when the caches use mixed or non-float dtypes.
func (m *Model) RowFormat() (dtype string, headDim int) {
	cs, err := m.caches()
	if err != nil || len(cs) == 0 {
		return "", 0
	}
	minRow := 0
	for _, c := range cs {
		var dt string
		switch c.p.DType {
		case "bfloat16", "bf16":
			dt = "bf16"
		case "float16", "f16":
			dt = "f16"
		default:
			return "", 0
		}
		if dtype == "" {
			dtype = dt
		} else if dtype != dt {
			return "", 0
		}
		if c.row%2 != 0 {
			return "", 0
		}
		if minRow == 0 || c.row < minRow {
			minRow = c.row
		}
	}
	// Every modern LLM head_dim is a multiple of 64 (64, 128, 256), so 64-element blocks never
	// cross a head or K/V cache boundary.
	if (minRow/2)%64 == 0 {
		return dtype, 64
	}
	return "", 0
}

// ExportRows copies the KV caches' rows of positions [from, to): position by position, the
// caches by name. The caches are written by position, so these rows are the whole state of
// the sequence before to, together with StateAt for a model with recurrent states.
func (m *Model) ExportRows(from, to int) ([]byte, error) {
	if m.released {
		return nil, errReleased
	}
	cs, err := m.caches()
	if err != nil {
		return nil, err
	}
	if from < 0 || to < from || to > m.Manifest.Config.MaxSeqLen {
		return nil, fmt.Errorf("iron: rows [%d, %d) of %d positions", from, to, m.Manifest.Config.MaxSeqLen)
	}
	if err := m.splitKV(); err != nil {
		return nil, err
	}
	rb := m.RowBytes()
	out := make([]byte, (to-from)*rb)
	o := 0
	for _, c := range cs {
		buf := m.buffer(m.decode, c.p.Argument)
		if err := buf.SyncFromDevice(c.p.Offset+from*c.row, (to-from)*c.row); err != nil {
			return nil, err
		}
		src := buf.Bytes()[c.p.Offset:]
		for p := from; p < to; p++ {
			copy(out[(p-from)*rb+o:], src[p*c.row:(p+1)*c.row])
		}
		o += c.row
	}
	m.qsaExport(out, rb, o, from, to)
	m.gptossExport(out, rb, o+m.qsaRowBytes(), from, to)
	m.gptossWinExport(out, rb, o+m.qsaRowBytes()+m.gptossRowBytes(), from, to)
	return out, nil
}

// ImportRows writes rows (ExportRows's layout) at positions from on.
func (m *Model) ImportRows(from int, rows []byte) error {
	m.gptossAttnForget(from)
	if m.released {
		return errReleased
	}
	cs, err := m.caches()
	if err != nil {
		return err
	}
	rb := m.RowBytes()
	if rb == 0 || len(rows)%rb != 0 {
		return fmt.Errorf("iron: %d bytes are no whole rows of %d", len(rows), rb)
	}
	n := len(rows) / rb
	if from < 0 || from+n > m.Manifest.Config.MaxSeqLen {
		return fmt.Errorf("iron: %d rows from %d past %d positions", n, from, m.Manifest.Config.MaxSeqLen)
	}
	m.known = min(m.known, from) // the rows' tokens: History's
	if m.rings {                 // the decode steps' rows before from, which a ring is filled with again
		if err := m.splitKV(); err != nil {
			return err
		}
	}
	o := 0
	for _, c := range cs {
		buf := m.buffer(m.decode, c.p.Argument)
		dst := buf.Bytes()[c.p.Offset:]
		for i := 0; i < n; i++ {
			copy(dst[(from+i)*c.row:(from+i+1)*c.row], rows[i*rb+o:i*rb+o+c.row])
		}
		if err := buf.SyncToDevice(c.p.Offset+from*c.row, n*c.row); err != nil {
			return err
		}
		o += c.row
	}
	m.qsaImport(rows, rb, o, from, n) // the sparse attention's rows, its groups from them on
	m.gptossImport(rows, rb, o+m.qsaRowBytes(), from, n)
	m.gptossWinImport(rows, rb, o+m.qsaRowBytes()+m.gptossRowBytes(), from, n)
	return m.joinKV(from, from+n)
}

// Resumable reports whether a sequence can go back to any position: the state is the KV caches
// written by position (Restartable), or besides them recurrent states whose slot a position
// reads can be copied (StateAt), with no ring caches.
func (m *Model) Resumable() bool {
	if m.Manifest.Restartable {
		return true
	}
	if len(m.Manifest.Checkpoints) == 0 || m.Manifest.Rings > 0 {
		return false
	}
	// every version places the states alike (one arena), as the caches
	for _, c := range m.Manifest.Checkpoints {
		p, ok := m.decode.m.Buffers[c.Buffer]
		if !ok || c.Slots < 1 || c.Chunk < 1 || p.Bytes%c.Slots != 0 {
			return false
		}
		for _, v := range []*version{m.prompt, m.placed, m.verify} {
			if v != nil && v.m.Buffers[c.Buffer] != p {
				return false
			}
		}
	}
	return true
}

// stateSlot is the slot of a recurrent state that a call starting at pos reads: 0 before the
// sequence, else the one its last chunk boundary's calls write (IRON's Checkpoints.at).
func stateSlot(c Checkpoint, pos int) int {
	if pos == 0 {
		return 0
	}
	if c.Ring > 0 { // the ring of the states (ring.go)
		return ((pos-1)/c.Chunk)%c.Ring + 1
	}
	return (pos-1)/c.Chunk + 1
}

// StateAt copies what a call starting at pos reads of the recurrent states, in their manifest
// order: with the rows before pos, it is the whole state of the sequence there. It is good while
// the positions before pos are not run again; the calls after pos change only that slot and
// later ones. Empty for a model without recurrent states. With StateBF16, a float32 state's
// values are rounded to bf16 (half the bytes; SetStateAt widens them back).
func (m *Model) StateAt(pos int) ([]byte, error) {
	if m.released {
		return nil, errReleased
	}
	if err := m.flushVerify(); err != nil {
		return nil, err
	}
	if err := m.ringCheck(pos); err != nil {
		return nil, err
	}
	var out []byte
	for _, c := range m.Manifest.Checkpoints {
		p, ok := m.decode.m.Buffers[c.Buffer]
		if !ok {
			return nil, fmt.Errorf("iron: no buffer %s of a recurrent state", c.Buffer)
		}
		size := p.Bytes / c.Slots
		off := p.Offset + stateSlot(c, pos)*size
		buf := m.buffer(m.decode, p.Argument)
		if err := buf.SyncFromDevice(off, size); err != nil {
			return nil, err
		}
		src := buf.Bytes()[off : off+size]
		if m.StateBF16 && isF32(p.DType) {
			raw := m.rawWords(c.Buffer)
			for i := 0; i+4 <= len(src); i += 4 {
				if raw(i) {
					out = append(out, src[i:i+4]...)
					continue
				}
				h := bf16(math.Float32frombits(binary.LittleEndian.Uint32(src[i:])))
				out = append(out, byte(h), byte(h>>8))
			}
			continue
		}
		out = append(out, src...)
	}
	return out, nil
}

// isF32 says whether a buffer's dtype is float32.
func isF32(dt string) bool { return dt == "float32" || dt == "f32" }

// rawWords says which 4-byte words of a slot of the float32 state buffer are not float32 values,
// kept as they are by StateBF16: a folded Gated DeltaNet's convolution rows, bf16 pairs at the
// start of each column's run (ConvPair).
func (m *Model) rawWords(buffer string) func(i int) bool {
	for _, e := range m.Manifest.ConvPairs {
		if e.State == buffer && e.Run > 0 {
			run, pair := 4*e.Run, 4*e.Pair
			return func(i int) bool { return i%run < pair }
		}
	}
	return func(int) bool { return false }
}

// packedBytes is the bytes of a slot of size bytes of buffer as StateAt gives it.
func (m *Model) packedBytes(buffer, dtype string, size int) int {
	if !m.StateBF16 || !isF32(dtype) {
		return size
	}
	raw, n := m.rawWords(buffer), 0
	for i := 0; i+4 <= size; i += 4 {
		if raw(i) {
			n += 4
		} else {
			n += 2
		}
	}
	return n
}

// StateBytes is the bytes StateAt gives.
func (m *Model) StateBytes() int {
	n := 0
	for _, c := range m.Manifest.Checkpoints {
		p, ok := m.decode.m.Buffers[c.Buffer]
		if !ok || c.Slots < 1 {
			continue
		}
		n += m.packedBytes(c.Buffer, p.DType, p.Bytes/c.Slots)
	}
	return n
}

// SetStateAt writes back what StateAt copied at pos, so that the next call can start there.
func (m *Model) SetStateAt(pos int, state []byte) error {
	if m.released {
		return errReleased
	}
	m.vkept.n = 0 // the states are these now
	o := 0
	for _, c := range m.Manifest.Checkpoints {
		p, ok := m.decode.m.Buffers[c.Buffer]
		if !ok {
			return fmt.Errorf("iron: no buffer %s of a recurrent state", c.Buffer)
		}
		size := p.Bytes / c.Slots
		packed := m.StateBF16 && isF32(p.DType)
		in := m.packedBytes(c.Buffer, p.DType, size)
		if o+in > len(state) {
			return fmt.Errorf("iron: %d bytes of state, the recurrent states take more", len(state))
		}
		off := p.Offset + stateSlot(c, pos)*size
		buf := m.buffer(m.decode, p.Argument)
		dst := buf.Bytes()[off : off+size]
		if packed {
			raw, j := m.rawWords(c.Buffer), o
			for i := 0; i+4 <= size; i += 4 {
				if raw(i) {
					copy(dst[i:i+4], state[j:j+4])
					j += 4
					continue
				}
				binary.LittleEndian.PutUint32(dst[i:], uint32(state[j])<<16|uint32(state[j+1])<<24)
				j += 2
			}
		} else {
			copy(dst, state[o:o+size])
		}
		if err := buf.SyncToDevice(off, size); err != nil {
			return err
		}
		o += in
	}
	if o != len(state) {
		return fmt.Errorf("iron: %d bytes of state, the recurrent states take %d", len(state), o)
	}
	m.ringWrote(pos - 1)
	return nil
}

// has reports whether placed names a buffer name.
func has(placed map[string]Placement, name string) bool {
	_, ok := placed[name]
	return ok
}
