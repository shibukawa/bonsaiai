package decode

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// KVFormat is how a session split at its attention holds the rows of its long caches: in the
// attention programs' chunks (KVChunks, the default), or on the host in a format of its own
// (SetKVFormat), from which each call's rows are gathered into the attention program's buffers.
type KVFormat int

const (
	// KVChunks holds the rows in fp16 in chunks of the attention programs, which a call reads
	// whole (masked).
	KVChunks KVFormat = iota
	// KVF16 holds the rows on the host in fp16 as the programs write them.
	KVF16
	// KVInt8 holds each group of kvGroup values as int8 with an fp16 scale (its largest
	// magnitude / 127): 34 bytes for 32 values, 53 % of fp16.
	KVInt8
	// KVInt4 holds each group of kvGroup values as 4 bit integers of -7..7 with an fp16 scale
	// (its largest magnitude / 7): 18 bytes for 32 values, 28 % of fp16.
	KVInt4
)

// kvGroup is the values of a group that share a scale (KVInt8, KVInt4).
const kvGroup = 32

// ParseKVFormat reads a format's name: chunks, f16, int8 or int4.
func ParseKVFormat(s string) (KVFormat, error) {
	switch s {
	case "", "chunks":
		return KVChunks, nil
	case "f16", "fp16":
		return KVF16, nil
	case "int8", "q8":
		return KVInt8, nil
	case "int4", "q4":
		return KVInt4, nil
	}
	return KVChunks, fmt.Errorf("decode: no KV format %q (chunks, f16, int8, int4)", s)
}

func (f KVFormat) String() string {
	switch f {
	case KVF16:
		return "f16"
	case KVInt8:
		return "int8"
	case KVInt4:
		return "int4"
	}
	return "chunks"
}

// RowBytes is the bytes of a row of d values (d a multiple of kvGroup for the integer formats).
func (f KVFormat) RowBytes(d int) int {
	switch f {
	case KVInt8:
		return d / kvGroup * (2 + kvGroup)
	case KVInt4:
		return d / kvGroup * (2 + kvGroup/2)
	}
	return 2 * d
}

// rowStore is a long cache the session holds on the host: every position's row of each head,
// position after position, in slabs of storeSlab positions allocated as the sequence reaches
// them.
type rowStore struct {
	f        KVFormat
	heads, d int
	row      int // the bytes of a head's row
	slabs    [][]byte
	scratch  []float32
	// centred holds the rows less each channel's mean over the first centreRows positions, which
	// it holds in fp16 (head) and adds back when a row is read: a few channels of gpt-oss's keys
	// carry an offset 8 to 16 times their spread over the positions, which otherwise takes each
	// group's scale. mu is the means, nil until the sequence passes centreRows
	centred bool
	head    []byte    // the first centreRows positions' rows, fp16, position after position
	mu      []float32 // heads × d
	back    []float32
}

// storeSlab is the positions of a slab of a rowStore.
const storeSlab = 1024

// centreRows is the positions of a centred rowStore held in fp16, whose mean it takes out of the
// rows after them.
const centreRows = 128

func newRowStore(f KVFormat, heads, d int) (*rowStore, error) {
	if f != KVF16 && d%kvGroup != 0 {
		return nil, fmt.Errorf("decode: rows of %d values do not split into groups of %d for %s", d, kvGroup, f)
	}
	return &rowStore{f: f, heads: heads, d: d, row: f.RowBytes(d), scratch: make([]float32, d)}, nil
}

// at gives the bytes of position pos's row of head h, allocating its slab when alloc is set; nil
// when it is not there.
func (r *rowStore) at(pos, h int, alloc bool) []byte {
	j := pos / storeSlab
	if j >= len(r.slabs) || r.slabs[j] == nil {
		if !alloc {
			return nil
		}
		for len(r.slabs) <= j {
			r.slabs = append(r.slabs, nil)
		}
		r.slabs[j] = make([]byte, storeSlab*r.heads*r.row)
	}
	o := ((pos%storeSlab)*r.heads + h) * r.row
	return r.slabs[j][o : o+r.row]
}

// put writes src, a row of d fp16 values, as position pos's row of head h. In a centred store
// a row before centreRows drops the means (the sequence written again from there), and the first
// row past them takes them.
func (r *rowStore) put(pos, h int, src []byte) {
	if r.centred && pos < centreRows {
		if r.head == nil {
			r.head = make([]byte, centreRows*r.heads*2*r.d)
		}
		o := (pos*r.heads + h) * 2 * r.d
		copy(r.head[o:o+2*r.d], src)
		r.mu = nil
		return
	}
	dst := r.at(pos, h, true)
	if r.f == KVF16 {
		copy(dst, src)
		return
	}
	vecops.F16ToF32(r.scratch, src)
	if r.centred {
		if r.mu == nil {
			r.takeMeans()
		}
		for i, m := range r.mu[h*r.d : (h+1)*r.d] {
			r.scratch[i] -= m
		}
	}
	encodeKVRow(dst, r.scratch, r.f)
}

// takeMeans is each head's channels' means over the first centreRows positions (zeros for rows
// never written).
func (r *rowStore) takeMeans() {
	r.mu = make([]float32, r.heads*r.d)
	if r.head == nil {
		return
	}
	row := make([]float32, r.d)
	for pos := range centreRows {
		for h := range r.heads {
			o := (pos*r.heads + h) * 2 * r.d
			vecops.F16ToF32(row, r.head[o:o+2*r.d])
			for i, x := range row {
				r.mu[h*r.d+i] += x
			}
		}
	}
	for i := range r.mu {
		r.mu[i] /= centreRows
	}
}

// get writes position pos's row of head h into dst as d fp16 values (zeros for a row never
// written).
func (r *rowStore) get(dst []byte, pos, h int) {
	if r.back == nil {
		r.back = make([]float32, r.d)
	}
	r.getInto(dst, pos, h, r.back)
}

// getInto is get with back, d values of scratch of the caller's: several goroutines read rows
// at once (gatherRows).
func (r *rowStore) getInto(dst []byte, pos, h int, back []float32) {
	if r.centred && pos < centreRows {
		if r.head == nil {
			clear(dst[:2*r.d])
			return
		}
		o := (pos*r.heads + h) * 2 * r.d
		copy(dst[:2*r.d], r.head[o:o+2*r.d])
		return
	}
	src := r.at(pos, h, false)
	if src == nil {
		clear(dst[:2*r.d])
		return
	}
	decodeKVRow(dst, src, r.f, r.d)
	if r.centred && r.mu != nil {
		vecops.F16ToF32(back, dst[:2*r.d])
		for i, m := range r.mu[h*r.d : (h+1)*r.d] {
			back[i] += m
		}
		vecops.F32ToF16(dst[:2*r.d], back)
	}
}

// bytes is the memory of the slabs.
func (r *rowStore) bytes() int64 {
	n := int64(len(r.head))
	for _, s := range r.slabs {
		n += int64(len(s))
	}
	return n
}

// encodeKVRow writes the values v in format f (KVInt8, KVInt4) into dst: each group its fp16
// scale (little endian) and its integers, round(v / scale) (KVInt4: two a byte, value i of the
// group in the low half of byte i and value i+16 in the high half, two's complement).
func encodeKVRow(dst []byte, v []float32, f KVFormat) {
	top := float32(127)
	if f == KVInt4 {
		top = 7
	}
	gb := f.RowBytes(kvGroup)
	for g := 0; g < len(v)/kvGroup; g++ {
		x := v[g*kvGroup : (g+1)*kvGroup]
		out := dst[g*gb : (g+1)*gb]
		var a float32
		for _, y := range x {
			a = max(a, float32(math.Abs(float64(y))))
		}
		sb := vecops.F16Bits(a / top)
		s := vecops.F16Value(sb)
		out[0], out[1] = byte(sb), byte(sb>>8)
		var inv float32
		if s > 0 && !math.IsInf(float64(s), 0) {
			inv = 1 / s
		}
		q := func(y float32) int {
			return int(max(-top, min(top, float32(math.RoundToEven(float64(y*inv))))))
		}
		if f == KVInt8 {
			for i, y := range x {
				out[2+i] = byte(int8(q(y)))
			}
			continue
		}
		for i := range kvGroup / 2 {
			out[2+i] = byte(q(x[i])&0xf) | byte(q(x[i+kvGroup/2])&0xf)<<4
		}
	}
}

// decodeKVRow writes the d values of the row src in format f into dst in fp16.
func decodeKVRow(dst, src []byte, f KVFormat, d int) {
	switch f {
	case KVF16:
		copy(dst[:2*d], src)
	case KVInt8:
		decodeI8(dst, src, d/kvGroup)
	case KVInt4:
		decodeI4(dst, src, d/kvGroup)
	}
}

// decodeI8Go is decodeI8 in Go: each value its integer times the group's scale, rounded to fp16
// once (as the NEON kernel's fp16 product).
func decodeI8Go(dst, src []byte, groups int) {
	for g := range groups {
		in := src[g*(2+kvGroup):]
		s := vecops.F16Value(uint16(in[0]) | uint16(in[1])<<8)
		out := dst[g*2*kvGroup:]
		for i := range kvGroup {
			h := vecops.F16Bits(float32(int8(in[2+i])) * s)
			out[2*i], out[2*i+1] = byte(h), byte(h>>8)
		}
	}
}

// decodeI4Go is decodeI4 in Go.
func decodeI4Go(dst, src []byte, groups int) {
	for g := range groups {
		in := src[g*(2+kvGroup/2):]
		s := vecops.F16Value(uint16(in[0]) | uint16(in[1])<<8)
		out := dst[g*2*kvGroup:]
		for i := range kvGroup / 2 {
			b := in[2+i]
			lo, hi := int8(b<<4)>>4, int8(b)>>4
			h := vecops.F16Bits(float32(lo) * s)
			out[2*i], out[2*i+1] = byte(h), byte(h>>8)
			h = vecops.F16Bits(float32(hi) * s)
			out[2*(i+kvGroup/2)], out[2*(i+kvGroup/2)+1] = byte(h), byte(h>>8)
		}
	}
}

// SetKVFormat has a session split at its attention hold its long caches on the host in f, from
// before its first step (or after Reset with nothing written since): each layer's call of the
// attention then gathers the rows its queries see (every position up to theirs, or those the
// layer's indexer keeps, llm.Indexed) into the attention program's buffers, in as few calls as
// the program's chunks take, rather than reading every chunk of the cache. The indexers' raw keys
// (kv_idx_N) are held in fp16 for KVF16 and in int8 otherwise. KVChunks goes back to the
// programs' chunks.
func (s *Session) SetKVFormat(f KVFormat) error {
	if s.chunks == nil && s.progs[0].p.RunPart == nil {
		if f == KVChunks {
			return nil
		}
		s.kvf = f // a whole program (a tier): for the one split at its attention it moves to
		return nil
	}
	if s.sparse != nil && f != KVChunks {
		return fmt.Errorf("decode: the two-level attention reads the programs' chunks, not the host's rows")
	}
	for _, cs := range s.chunks {
		for _, b := range cs {
			if b != nil {
				b.Close()
			}
		}
	}
	s.chunks = map[string][]Buf{}
	s.kvf, s.store = f, nil
	return s.makeStores()
}

// makeStores makes the host's stores of the session's long caches in its format (SetKVFormat).
func (s *Session) makeStores() error {
	if s.kvf == KVChunks {
		return nil
	}
	s.store = map[string]*rowStore{}
	for _, c := range s.kv {
		if c.chunk == 0 {
			continue
		}
		f, err := s.storeFormat(c.out)
		if err != nil {
			return err
		}
		r, err := newRowStore(f, c.heads, c.d)
		if err != nil {
			return err
		}
		// the keys less their channels' means (BONSAIAI_DEV's kv.centre)
		r.centred = f != KVF16 && strings.HasPrefix(c.out, "kv_k_") && devenv.On("kv.centre")
		s.store[c.out] = r
	}
	return nil
}

// storeFormat is the format the host holds the cache out in: the session's, the indexers' raw keys
// (kv_idx_N) in int8 unless it is f16, and the keys (kv_k_N) in BONSAIAI_DEV's kv.keys when given.
func (s *Session) storeFormat(out string) (KVFormat, error) {
	f := s.kvf
	if strings.HasPrefix(out, "kv_idx_") && f != KVF16 {
		f = KVInt8
	}
	if v := devenv.Value("kv.keys"); v != "" && strings.HasPrefix(out, "kv_k_") {
		kf, err := ParseKVFormat(v)
		if err != nil || kf == KVChunks {
			return f, fmt.Errorf("decode: kv.keys %q is not f16, int8 or int4", v)
		}
		f = kf
	}
	return f, nil
}

// KVFormat is the format the session holds its long caches in (SetKVFormat).
func (s *Session) KVFormat() KVFormat { return s.kvf }

// putRow writes src, fp16, as position pos's row of head h of the cache c the session holds.
func (s *Session) putRow(c *kvCache, pos, h int, src []byte) error {
	if r := s.store[c.out]; r != nil {
		r.put(pos, h, src)
		return nil
	}
	j, slot := c.locate(pos)
	in, err := s.part(c, j, true)
	if err != nil {
		return err
	}
	L := c.span(j)
	copy(in[2*(h*L+slot)*c.d:2*(h*L+slot+1)*c.d], src)
	return nil
}

// getRow writes position pos's row of head h of the cache c the session holds into dst, fp16
// (zeros for a row never written).
func (s *Session) getRow(dst []byte, c *kvCache, pos, h int) {
	if r := s.store[c.out]; r != nil {
		r.get(dst, pos, h)
		return
	}
	j, slot := c.locate(pos)
	in, _ := s.part(c, j, false)
	if in == nil {
		clear(dst[:2*c.d])
		return
	}
	L := c.span(j)
	copy(dst[:2*c.d], in[2*(h*L+slot)*c.d:2*(h*L+slot+1)*c.d])
}

// storeBytes is the memory of the host's stores.
func (s *Session) storeBytes() int64 {
	var n int64
	for _, r := range s.store {
		n += r.bytes()
	}
	return n
}

// attendStore attends for the layer after part i of st's program over the rows the session
// holds on the host (SetKVFormat), its step's keys and values written: the positions some query
// of the step sees (up to its own, those its indexer keeps when keeps has its row), gathered in
// order into the buffers of the shortest attention program that holds them, or of the longest in
// as many calls as they take, merged. A layer whose query is the last token's alone
// (Session.oneRow) attends on the program of the fewest tokens per step, as attendOne. A layer
// with sinks (gpt-oss) has them added in the merge, or by the program that takes them (Sink) when
// the positions take one call.
func (s *Session) attendStore(st *step, layer int, kc, vc *kvCache, rows, valid int, keeps [][]bool) error {
	p := st.p
	n := min(valid, rows) // the step's queries
	ast := st             // the step whose attention programs run
	one := s.oneRow(p, layer)
	if one {
		ast = &s.progs[0]
		if ast == st || ast.p.RunPart == nil {
			return fmt.Errorf("decode: layer %d attends for the last token alone, and no program of fewer tokens per step runs it", layer)
		}
	}
	aq := ast.q
	// query row t's position and the positions its indexer keeps (nil: all up to it)
	query := func(t int) (int, []bool) {
		tt := min(t, n-1)
		if one {
			tt = n - 1
		}
		var keep []bool
		if keeps != nil {
			keep = keeps[tt]
		}
		return s.pos + tt, keep
	}
	last, _ := query(aq - 1)
	if !one {
		last, _ = query(n - 1)
	}
	sel := ast.sel[:0]
	all := keeps == nil
	if !all {
		for t := range min(aq, n) {
			if _, k := query(t); k == nil {
				all = true
			}
		}
	}
	for k := 0; k <= last; k++ {
		if all {
			sel = append(sel, int32(k))
			continue
		}
		for t := range min(aq, n) {
			if _, keep := query(t); k < len(keep) && keep[k] {
				sel = append(sel, int32(k))
				break
			}
		}
	}
	ast.sel = sel
	att := ast.p.Attn
	for _, a := range ast.p.Smaller {
		if a.Chunk >= len(sel) && a.Chunk < att.Chunk {
			att = a
		}
	}
	calls := (len(sel) + att.Chunk - 1) / att.Chunk
	sinks := len(s.sinks[layer]) > 0
	if sinks && att.Sink != nil {
		if calls > 1 {
			return fmt.Errorf("decode: layer %d has sinks, which its program takes, over %d calls", layer, calls)
		}
		s.putSinks(att, layer)
	}
	merged := calls > 1 || sinks && att.Sink == nil // the calls' outputs go through the merge
	// the queries, the token's row alone where the layer computes that one
	qb := p.Out[fmt.Sprintf("attn_q_%d", layer)]
	heads, d := kc.heads, kc.d
	qh := len(qb) / (2 * d) // query heads × rows
	if one {
		for h := range qh {
			for r := range aq {
				copy(att.Q[2*(h*aq+r)*d:2*(h*aq+r+1)*d], qb[2*h*d:2*(h+1)*d])
			}
		}
	} else {
		copy(att.Q, qb)
	}
	if ast.gather == nil {
		ast.gather = map[int][3]Buf{}
	}
	gc := att.Chunk
	g, ok := ast.gather[gc]
	if !ok {
		for i := range 3 {
			size := 2 * heads * gc * d
			if i == 2 {
				size = 2 * aq * gc
			}
			b, err := ast.p.Attn.NewBuf(size)
			if err != nil {
				return err
			}
			g[i] = b
		}
		ast.gather[gc] = g
	}
	hide := vecops.F16Bits(-1e4)
	if merged {
		ast.merge.Reset()
	}
	for ci := range calls {
		part := sel[ci*gc : min((ci+1)*gc, len(sel))]
		kb, vb, mb := g[0].Bytes(), g[1].Bytes(), g[2].Bytes()
		s.gatherRows(kb, vb, kc, vc, part, gc)
		for t := range aq {
			qpos, keep := query(t)
			m := mb[2*t*gc : 2*(t+1)*gc]
			for i := range gc {
				var v uint16
				if i >= len(part) {
					v = hide
				} else if at := int(part[i]); at > qpos || keep != nil && (at >= len(keep) || !keep[at]) {
					v = hide
				}
				m[2*i], m[2*i+1] = byte(v), byte(v>>8)
			}
		}
		if err := att.Run(g[0], g[1], g[2]); err != nil {
			return fmt.Errorf("decode: attention of layer %d over its gathered positions: %w", layer, err)
		}
		if merged {
			bonsaiai.DecodeF16(ast.o[0], att.O)
			bonsaiai.DecodeF16(ast.o[1], att.M)
			bonsaiai.DecodeF16(ast.o[2], att.L)
			ast.merge.Add(ast.o[0], ast.o[1], ast.o[2])
		}
	}
	if merged {
		s.addSink(layer, ast.merge, aq)
		ast.merge.Result(ast.res)
	} else if !one {
		if b, ok := p.In[fmt.Sprintf("attn_o_%d", layer)]; ok && len(b) == len(att.O) {
			copy(b, att.O)
			return nil
		}
		bonsaiai.DecodeF16(ast.res, att.O)
	} else {
		bonsaiai.DecodeF16(ast.res, att.O)
	}
	if !one {
		putAttnOut(p, layer, ast.res)
		return nil
	}
	res := make([]float32, qh*d)
	for h := range qh {
		copy(res[h*d:(h+1)*d], ast.res[h*aq*d:(h*aq+1)*d])
	}
	putAttnOut(p, layer, res)
	return nil
}

// gatherWorkers is the goroutines that read the rows of a call of the attention (gatherRows);
// gatherMin the rows below which one does (a variable for the tests).
const gatherWorkers = 4

var gatherMin = 512

// gatherRows writes the keys' and values' rows of the positions part, the host's, into kb and vb
// (1, heads, gc, d: head after head, a position's row at its index in part), in gatherWorkers
// goroutines.
func (s *Session) gatherRows(kb, vb []byte, kc, vc *kvCache, part []int32, gc int) {
	kr, vr := s.store[kc.out], s.store[vc.out]
	heads, row := kc.heads, 2*kc.d
	one := func(lo, hi int, back []float32) {
		for i := lo; i < hi; i++ {
			at := int(part[i])
			for h := range heads {
				o := (h*gc + i) * row
				kr.getInto(kb[o:o+row], at, h, back)
				vr.getInto(vb[o:o+row], at, h, back)
			}
		}
	}
	w := gatherWorkers
	if len(part) < gatherMin {
		w = 1
	}
	if s.gatherBack == nil {
		s.gatherBack = make([][]float32, gatherWorkers)
		for i := range s.gatherBack {
			s.gatherBack[i] = make([]float32, max(kc.d, vc.d))
		}
	}
	if w == 1 {
		one(0, len(part), s.gatherBack[0])
		return
	}
	var wg sync.WaitGroup
	n := (len(part) + w - 1) / w
	for k := range w {
		lo, hi := k*n, min((k+1)*n, len(part))
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			one(lo, hi, s.gatherBack[k])
		}()
	}
	wg.Wait()
}

// HeldRowBytes is the memory a position of the long caches takes as the session holds them: in
// its format on the host (SetKVFormat), else in fp16 (RowBytes).
func (s *Session) HeldRowBytes() int {
	if s.kvf == KVChunks {
		return s.RowBytes()
	}
	n := 0
	for _, c := range s.longCaches() {
		f, err := s.storeFormat(c.out)
		if err != nil {
			f = s.kvf // makeStores has reported it
		}
		n += c.heads * f.RowBytes(c.d)
	}
	return n
}

// heldRows are the host's rows of a Save, by the cache's output, in the session's format.
type heldRows map[string]heldStore

// heldStore is a rowStore's rows of a Save: the slabs up to its position, and a centred store's
// first rows and means.
type heldStore struct {
	slabs [][]byte
	head  []byte
	mu    []float32
}

func (h heldRows) bytes() int64 {
	var n int64
	for _, st := range h {
		n += int64(len(st.head) + 4*len(st.mu))
		for _, b := range st.slabs {
			n += int64(len(b))
		}
	}
	return n
}

// saveStore copies the host's rows of the positions before pos.
func (s *Session) saveStore(pos int) heldRows {
	out := heldRows{}
	for out_, r := range s.store {
		var st heldStore
		for j := 0; j*storeSlab < pos && j < len(r.slabs); j++ {
			if r.slabs[j] == nil {
				st.slabs = append(st.slabs, nil)
				continue
			}
			n := min(pos-j*storeSlab, storeSlab) * r.heads * r.row
			st.slabs = append(st.slabs, append([]byte(nil), r.slabs[j][:n]...))
		}
		if r.head != nil {
			n := min(pos, centreRows) * r.heads * 2 * r.d
			st.head = append(make([]byte, 0, len(r.head)), r.head[:n]...)
		}
		if pos > centreRows {
			st.mu = slices.Clone(r.mu)
		}
		out[out_] = st
	}
	return out
}

// restoreStore puts rows of saveStore back, and has the indexers take the raw keys of the
// positions before pos again.
func (s *Session) restoreStore(h heldRows, pos int) {
	for out, st := range h {
		r := s.store[out]
		if r == nil {
			continue
		}
		for j, b := range st.slabs {
			if b == nil {
				continue
			}
			r.at(j*storeSlab, 0, true) // the slab allocated
			copy(r.slabs[j], b)
		}
		if st.head != nil {
			if r.head == nil {
				r.head = make([]byte, centreRows*r.heads*2*r.d)
			}
			copy(r.head, st.head)
		}
		r.mu = slices.Clone(st.mu)
	}
	s.indexersFrom(0, pos)
}
