package iron

import (
	"fmt"
	"math"
	"slices"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// The sparse attention's keys, values and indexer keys (qsa.go) are kept on the host, in host
// memory the system may page, not pinned: the device writes a call's rows into states of a
// prompt chunk's rows, and the qsa step copies them into a layer's stores (qsaStore) in the
// model's format (KVFormat): bf16 as the device computed them, int8 (a scale a head) or int4 (a
// scale every 32 values). The attention reads them back in f32.

// KVFormat is how the host keeps the sparse attention's rows.
type KVFormat int

const (
	KVBF16 KVFormat = iota // as the device wrote them: 2 bytes a value
	KVInt8                 // symmetric, a float32 scale a head: about 1 byte a value
	KVInt4                 // symmetric, a float32 scale every 32 values: about 0.63 bytes a value
)

// kvInt4Group is the values of an int4 row that share a scale.
const kvInt4Group = 32

func (f KVFormat) String() string {
	switch f {
	case KVInt8:
		return "int8"
	case KVInt4:
		return "int4"
	}
	return "bf16"
}

// ParseKVFormat reads bf16, int8 or int4.
func ParseKVFormat(s string) (KVFormat, error) {
	switch s {
	case "bf16", "":
		return KVBF16, nil
	case "int8":
		return KVInt8, nil
	case "int4":
		return KVInt4, nil
	}
	return 0, fmt.Errorf("iron: keys and values in %q (bf16, int8 or int4)", s)
}

// KVFormatFor is the format by a machine's memory in GB: bf16 from 48, int8 from 24, int4 below
// (the catalog's variants of Qwen4-35B-A3B: 16, 24 and 48 GB).
func KVFormatFor(gb int) KVFormat {
	switch {
	case gb >= 48:
		return KVBF16
	case gb >= 24:
		return KVInt8
	}
	return KVInt4
}

// qsaPage is the positions a store allocates at once.
const qsaPage = 1024

// qsaStore is one kind of a layer's rows by position: w values a row, in groups of head values
// (int8's scale; int4's is every kvInt4Group).
type qsaStore struct {
	f      KVFormat
	w      int
	group  int // values a scale
	bytes  int // data bytes a row
	data   [][]byte
	scales [][]float32
}

func newQSAStore(f KVFormat, w, head int) *qsaStore {
	s := &qsaStore{f: f, w: w}
	switch f {
	case KVBF16:
		s.bytes = 2 * w
	case KVInt8:
		s.group, s.bytes = head, w
	case KVInt4:
		s.group, s.bytes = kvInt4Group, (w+1)/2
	}
	if s.group > 0 && w%s.group != 0 {
		s.group = w
	}
	return s
}

// at returns the page of position p's data and scales, allocated where missing, and its row there.
func (s *qsaStore) at(p int) ([]byte, []float32, int) {
	pg, r := p/qsaPage, p%qsaPage
	for len(s.data) <= pg {
		s.data = append(s.data, nil)
		s.scales = append(s.scales, nil)
	}
	if s.data[pg] == nil {
		s.data[pg] = make([]byte, qsaPage*s.bytes)
		if s.group > 0 {
			s.scales[pg] = make([]float32, qsaPage*(s.w/s.group))
		}
	}
	return s.data[pg], s.scales[pg], r
}

// Bytes is the memory the store holds.
func (s *qsaStore) Bytes() int64 {
	var n int64
	for i, d := range s.data {
		n += int64(len(d)) + 4*int64(len(s.scales[i]))
	}
	return n
}

// put writes position p's row from bf16 values (src, 2w bytes); tmp holds w floats.
func (s *qsaStore) put(p int, src []byte, tmp []float32) {
	data, scales, r := s.at(p)
	if s.f == KVBF16 {
		copy(data[r*s.bytes:(r+1)*s.bytes], src[:2*s.w])
		return
	}
	vecops.BF16ToF32(tmp[:s.w], src)
	ng := s.w / s.group
	row := data[r*s.bytes : (r+1)*s.bytes]
	q := 127.0
	if s.f == KVInt4 {
		q = 7
	}
	for g := range ng {
		vals := tmp[g*s.group : (g+1)*s.group]
		var top float32
		for _, v := range vals {
			top = max(top, float32(math.Abs(float64(v))))
		}
		sc := top / float32(q)
		scales[r*ng+g] = sc
		inv := float32(0)
		if sc > 0 {
			inv = 1 / sc
		}
		for i, v := range vals {
			k := g*s.group + i
			x := int(math.RoundToEven(float64(v * inv)))
			x = min(max(x, -int(q)), int(q))
			if s.f == KVInt8 {
				row[k] = byte(int8(x))
				continue
			}
			n := byte(x + 8)
			if k%2 == 0 {
				row[k/2] = row[k/2]&0xf0 | n
			} else {
				row[k/2] = row[k/2]&0x0f | n<<4
			}
		}
	}
}

// get reads position p's row into dst (w floats), rounded to bf16 as the device's values are;
// a position never written reads zeros.
func (s *qsaStore) get(p int, dst []float32) { s.getRange(p, 0, s.w, dst) }

// getRange reads values [off, off+n) of position p's row into dst (n floats); off and n whole
// groups of a scale.
func (s *qsaStore) getRange(p, off, n int, dst []float32) {
	pg, r := p/qsaPage, p%qsaPage
	if pg >= len(s.data) || s.data[pg] == nil {
		clear(dst[:n])
		return
	}
	row := s.data[pg][r*s.bytes : (r+1)*s.bytes]
	if s.f == KVBF16 {
		vecops.BF16ToF32(dst[:n], row[2*off:])
		return
	}
	ng := s.w / s.group
	scales := s.scales[pg][r*ng+off/s.group : r*ng+(off+n)/s.group]
	for gi, sc := range scales {
		g := off/s.group + gi
		out := dst[gi*s.group : (gi+1)*s.group]
		k0 := g * s.group
		if s.f == KVInt8 {
			for i := range out {
				out[i] = roundFiniteBF16(float32(int8(row[k0+i])) * sc)
			}
			continue
		}
		for i := range out {
			k := k0 + i
			b := row[k/2]
			if k%2 == 1 {
				b >>= 4
			}
			out[i] = roundFiniteBF16(float32(int(b&0x0f)-8) * sc)
		}
	}
}

// getBF16 writes position p's row as bf16 into dst (2w bytes): ExportRows'.
func (s *qsaStore) getBF16(p int, dst []byte, tmp []float32) {
	pg, r := p/qsaPage, p%qsaPage
	if s.f == KVBF16 && pg < len(s.data) && s.data[pg] != nil {
		copy(dst[:2*s.w], s.data[pg][r*s.bytes:(r+1)*s.bytes])
		return
	}
	s.get(p, tmp[:s.w])
	for i, v := range tmp[:s.w] {
		putBF16(dst, i, v)
	}
}

// qsaLayers is the export's layers with a qsa step and their shapes (the decode step's), by layer.
func (m *Model) qsaLayers() []*HostStep {
	if m.decode == nil {
		return nil
	}
	var out []*HostStep
	for i := range m.decode.m.Host {
		if h := &m.decode.m.Host[i]; h.Kind == "qsa" && h.QSA != nil {
			out = append(out, h)
		}
	}
	slices.SortFunc(out, func(a, b *HostStep) int { return a.Layer - b.Layer })
	return out
}

// qsaRowBytes is the bytes of a position of the host's rows in ExportRows (bf16: each qsa
// layer's keys, values and indexer keys).
func (m *Model) qsaRowBytes() int {
	n := 0
	for _, h := range m.qsaLayers() {
		s := h.QSA
		n += 2 * (2*s.KVHeads*s.HeadDim + s.IndexDim)
	}
	return n
}

// qsaLayer is layer's state, made in the model's format where missing.
func (m *Model) qsaLayer(layer int, s *QSA) *qsaState {
	if m.qsa == nil {
		m.qsa = map[int]*qsaState{}
		if e := devenv.Value("iron.kv"); e != "" { // BONSAIAI_DEV=iron.kv=bf16|int8|int4
			if f, err := ParseKVFormat(e); err == nil {
				m.KVFormat = f
			} else {
				m.logf("%v: keeping %s", err, m.KVFormat)
			}
		}
		m.logf("sparse attention: keys and values on the host in %s", m.KVFormat)
	}
	st := m.qsa[layer]
	if st == nil {
		W := s.KVHeads * s.HeadDim
		st = &qsaState{
			k:  newQSAStore(m.KVFormat, W, s.HeadDim),
			v:  newQSAStore(m.KVFormat, W, s.HeadDim),
			ik: newQSAStore(m.KVFormat, s.IndexDim, s.IndexDim),
		}
		m.qsa[layer] = st
	}
	return st
}

// qsaExport appends positions [from, to)'s host rows of every qsa layer, position by position
// after the device caches' (out holds rb bytes a position, the host's at offset o).
func (m *Model) qsaExport(out []byte, rb, o, from, to int) {
	for _, h := range m.qsaLayers() {
		s := h.QSA
		st := m.qsaLayer(h.Layer, s)
		tmp := make([]float32, max(s.KVHeads*s.HeadDim, s.IndexDim))
		for _, x := range []*qsaStore{st.k, st.v, st.ik} {
			for p := from; p < to; p++ {
				x.getBF16(p, out[(p-from)*rb+o:], tmp)
			}
			o += 2 * x.w
		}
	}
}

// qsaImport writes n positions of host rows from from (ExportRows' layout) into the stores.
func (m *Model) qsaImport(rows []byte, rb, o, from, n int) {
	m.qsaForget(from)
	for _, h := range m.qsaLayers() {
		s := h.QSA
		st := m.qsaLayer(h.Layer, s)
		tmp := make([]float32, max(s.KVHeads*s.HeadDim, s.IndexDim))
		for _, x := range []*qsaStore{st.k, st.v, st.ik} {
			for i := range n {
				x.put(from+i, rows[i*rb+o:], tmp)
			}
			o += 2 * x.w
		}
	}
}

// roundFiniteBF16 rounds a finite x to bf16 (to nearest, ties to even): bf16's rounding without
// its NaN case.
func roundFiniteBF16(x float32) float32 {
	b := math.Float32bits(x)
	return math.Float32frombits((b + 0x7fff + (b>>16)&1) &^ 0xffff)
}
