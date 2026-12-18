package iron

import (
	"fmt"
	"strconv"
	"strings"
)

// GptOssWindow is a gptoss_window step's shape (tools/amd/iron_gptoss.py's GptOssWindowHost): a
// sliding layer's keys and values, Groups x Dim bf16 a position each, and the prompt's staging
// span's Prefix rows before the chunk's.
type GptOssWindow struct {
	Groups int `json:"groups"`
	Dim    int `json:"dim"`
	Prefix int `json:"prefix"`
}

// gptossWinStore is a sliding layer's keys and values on the host (bf16 as the device wrote
// them), in pages of gptossPage positions made as the positions come: the device keeps only the
// decode step's ring of the window and a prompt chunk's staging span, so these rows are the
// layer's state (a ring filled again where a sequence goes back, ExportRows).
type gptossWinStore struct {
	row   int      // bytes of a position's keys (as many of its values)
	pages [][]byte // [page]: gptossPage positions of keys then values (2 x row each)
}

func (s *gptossWinStore) at(p int) []byte {
	pg := p / gptossPage
	for len(s.pages) <= pg {
		s.pages = append(s.pages, hostAlloc(gptossPage*2*s.row))
	}
	r := p % gptossPage
	return s.pages[pg][r*2*s.row : (r+1)*2*s.row]
}

// put writes position p's keys and values (row bytes each).
func (s *gptossWinStore) put(p int, keys, vals []byte) {
	b := s.at(p)
	copy(b[:s.row], keys[:s.row])
	copy(b[s.row:], vals[:s.row])
}

// get reads position p's keys and values (zero where nothing was put).
func (s *gptossWinStore) get(p int, keys, vals []byte) {
	if p/gptossPage >= len(s.pages) {
		clear(keys[:s.row])
		clear(vals[:s.row])
		return
	}
	b := s.at(p)
	copy(keys[:s.row], b[:s.row])
	copy(vals[:s.row], b[s.row:])
}

// closeGptoss gives back the host's copies of gpt-oss's keys and values (hostAlloc's pages).
func (m *Model) closeGptoss() {
	for _, st := range m.win {
		for _, b := range st.pages {
			hostFree(b)
		}
	}
	m.win = nil
	if m.attn != nil {
		for _, st := range m.attn.i8 {
			st.free()
		}
		m.attn.i8 = nil
	}
}

// winStore is sliding layer's host keys and values (row bytes a position each), made where missing.
func (m *Model) winStore(layer, row int) *gptossWinStore {
	if m.win == nil {
		m.win = map[int]*gptossWinStore{}
	}
	st := m.win[layer]
	if st == nil {
		st = &gptossWinStore{row: row}
		m.win[layer] = st
	}
	return st
}

// gptossWindowLayers are the prompt's gptoss_window steps (a sliding layer each, by layer).
func (m *Model) gptossWindowLayers() []*HostStep {
	if m.prompt == nil {
		return nil
	}
	var out []*HostStep
	for i := range m.prompt.m.Host {
		if h := &m.prompt.m.Host[i]; h.Kind == "gptoss_window" && h.GptOssWindow != nil {
			out = append(out, h)
		}
	}
	return out
}

// gptossWindowLayer is the layer of a cache prefix ("model.layers.4.cache") whose keys and
// values the host keeps (a gptoss_window step's), and their row's bytes; ok false for another.
func (m *Model) gptossWindowLayer(prefix string) (layer, row int, ok bool) {
	s, found := strings.CutPrefix(prefix, "model.layers.")
	if !found {
		return 0, 0, false
	}
	s, found = strings.CutSuffix(s, ".cache")
	if !found {
		return 0, 0, false
	}
	l, err := strconv.Atoi(s)
	if err != nil {
		return 0, 0, false
	}
	for _, h := range m.gptossWindowLayers() {
		if h.Layer == l {
			return l, 2 * h.GptOssWindow.Groups * h.GptOssWindow.Dim, true
		}
	}
	return 0, 0, false
}

// gptossWindow runs a prompt chunk's host step gptoss_window of layer h.Layer: its reads the
// chunk's keys and values (rows of them from start, from row 0) into the layer's host copy; its
// writes the staging span's prefix keys and values (2 x Prefix rows), the o = min(start, Prefix)
// rows before start at [Prefix - o, Prefix) (tools/amd/iron_gptoss.py's _attend_window).
func (m *Model) gptossWindow(v *version, h *HostStep, start, rows int) error {
	w := h.GptOssWindow
	if w == nil || len(h.Reads) != 2 || len(h.Writes) != 2 || w.Groups <= 0 || w.Dim <= 0 || w.Prefix < 0 {
		return fmt.Errorf("iron: gptoss_window of layer %d: no shape, or %d reads and %d writes", h.Layer, len(h.Reads), len(h.Writes))
	}
	r := 2 * w.Groups * w.Dim
	k, err := m.viewRegion(v, h.Reads[0], rows*r)
	if err != nil {
		return err
	}
	vv, err := m.viewRegion(v, h.Reads[1], rows*r)
	if err != nil {
		return err
	}
	st := m.winStore(h.Layer, r)
	for i := range rows {
		st.put(start+i, k[i*r:], vv[i*r:])
	}
	o := min(start, w.Prefix)
	if o == 0 {
		return nil
	}
	P := w.Prefix
	pk, pv := make([]byte, P*r), make([]byte, P*r)
	for i := range o {
		st.get(start-o+i, pk[(P-o+i)*r:], pv[(P-o+i)*r:])
	}
	if err := m.writeRegion(v, h.Writes[0], pk); err != nil {
		return err
	}
	return m.writeRegion(v, h.Writes[1], pv)
}

// gptossWinRowBytes is a position's bytes of the sliding layers' host rows in ExportRows: each
// such layer's keys, then its values.
func (m *Model) gptossWinRowBytes() int {
	n := 0
	for _, h := range m.gptossWindowLayers() {
		n += 2 * 2 * h.GptOssWindow.Groups * h.GptOssWindow.Dim
	}
	return n
}

// gptossWinExport writes positions [from, to)'s sliding layers' host rows at offset o of each
// position's rb bytes of out.
func (m *Model) gptossWinExport(out []byte, rb, o, from, to int) {
	for _, h := range m.gptossWindowLayers() {
		r := 2 * h.GptOssWindow.Groups * h.GptOssWindow.Dim
		st := m.winStore(h.Layer, r)
		for p := from; p < to; p++ {
			b := out[(p-from)*rb+o:]
			st.get(p, b[:r], b[r:2*r])
		}
		o += 2 * r
	}
}

// gptossWinImport puts n positions from from of rows (ExportRows' layout, the sliding layers'
// host rows at offset o) into their host copies.
func (m *Model) gptossWinImport(rows []byte, rb, o, from, n int) {
	for _, h := range m.gptossWindowLayers() {
		r := 2 * h.GptOssWindow.Groups * h.GptOssWindow.Dim
		st := m.winStore(h.Layer, r)
		for i := range n {
			b := rows[i*rb+o:]
			st.put(from+i, b[:r], b[r:2*r])
		}
		o += 2 * r
	}
}
