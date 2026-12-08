package experts

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"maps"
	"os"
	"slices"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// Stats are the importance of each expert's columns as the host ran it (llama.cpp's imatrix, its
// experts' kind): by layer and expert, the sum of the squares of each value of the inputs of the
// gate and up products (hidden) and of the activations the down products take (inter), and the
// rows they summed. The rows' weights of the experts are not in them, as imatrix's are not.
// internal/lowbit rounds a matrix's rows with In (gate and up) or Act (down) / N as the weights of
// their columns.
type Stats struct {
	mu     sync.Mutex
	hidden int
	inter  int
	layers map[int]*LayerStats
}

// LayerStats are a layer's Stats.
type LayerStats struct {
	In  []float64 // experts × hidden
	Act []float64 // experts × inter
	N   []float64 // experts
}

// CollectStats makes h sum Stats from now on, every call run a row at a time on the CPU.
func (h *Host) CollectStats() *Stats {
	s := &Stats{}
	h.collectInto(s)
	return s
}

// collectInto makes h sum its statistics into s (empty, or of h's shape) from now on.
func (h *Host) collectInto(s *Stats) {
	E, H, I := h.shape.Experts, h.shape.Hidden, h.shape.Inter
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.layers == nil {
		s.hidden, s.inter, s.layers = H, I, map[int]*LayerStats{}
	}
	for l, hl := range h.layers {
		ls := s.layers[l]
		if ls == nil || len(ls.N) != E || s.hidden != H || s.inter != I {
			ls = &LayerStats{In: make([]float64, E*H), Act: make([]float64, E*I), N: make([]float64, E)}
			s.layers[l] = ls
		}
		hl.st = &layerStats{s: s, ls: ls}
	}
	h.stats = s
}

// Rows is the runs of experts the statistics summed in their first layer (the rows times the
// experts a row runs).
func (s *Stats) Rows() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	first := -1
	for l := range s.layers {
		if first < 0 || l < first {
			first = l
		}
	}
	if first < 0 {
		return 0
	}
	var n float64
	for _, v := range s.layers[first].N {
		n += v
	}
	return n
}

// layerStats is where runRow adds a row's statistics.
type layerStats struct {
	s  *Stats
	ls *LayerStats
}

func (t *layerStats) add(e int, x []float32, act []float32) {
	t.s.mu.Lock()
	defer t.s.mu.Unlock()
	H, I := t.s.hidden, t.s.inter
	in, a := t.ls.In[e*H:(e+1)*H], t.ls.Act[e*I:(e+1)*I]
	for i, v := range x {
		in[i] += float64(v) * float64(v)
	}
	for i, v := range act {
		a[i] += float64(v) * float64(v)
	}
	t.ls.N[e]++
}

// Layer is layer l's statistics, nil for none.
func (s *Stats) Layer(l int) *LayerStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.layers[l]
}

// Add adds o's sums to s's (of the same shape).
func (s *Stats) Add(o *Stats) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.hidden != o.hidden || s.inter != o.inter {
		return fmt.Errorf("experts: statistics of %d x %d added to %d x %d", o.hidden, o.inter, s.hidden, s.inter)
	}
	for l, ol := range o.layers {
		ls := s.layers[l]
		if ls == nil {
			s.layers[l] = &LayerStats{In: slices.Clone(ol.In), Act: slices.Clone(ol.Act), N: slices.Clone(ol.N)}
			continue
		}
		for _, p := range [][2][]float64{{ls.In, ol.In}, {ls.Act, ol.Act}, {ls.N, ol.N}} {
			if len(p[0]) != len(p[1]) {
				return fmt.Errorf("experts: statistics of layer %d of another number of experts", l)
			}
			for i, v := range p[1] {
				p[0][i] += v
			}
		}
	}
	return nil
}

// Save writes s to path: a safetensors file of float64 tensors L.in, L.act and L.n a layer.
func (s *Stats) Save(path string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []safetensors.Out
	for _, l := range slices.Sorted(maps.Keys(s.layers)) {
		ls := s.layers[l]
		E := len(ls.N)
		for _, t := range []struct {
			name  string
			v     []float64
			shape []int
		}{{"in", ls.In, []int{E, s.hidden}}, {"act", ls.Act, []int{E, s.inter}}, {"n", ls.N, []int{E}}} {
			var b bytes.Buffer
			binary.Write(&b, binary.LittleEndian, t.v)
			out = append(out, safetensors.Out{Name: fmt.Sprintf("%d.%s", l, t.name), DType: "F64", Shape: t.shape, Size: int64(b.Len()), Data: &b})
		}
	}
	return safetensors.Write(path, out, map[string]string{"format": "bonsaiai-experts-stats"})
}

// AddTo adds s to the statistics in path (none when it is not there) and writes them back.
func (s *Stats) AddTo(path string) error {
	all := s
	if old, err := LoadStats(path); err == nil {
		if err := old.Add(s); err != nil {
			return err
		}
		all = old
	} else if _, serr := os.Stat(path); serr == nil {
		return err
	}
	return all.Save(path)
}

// LoadStats reads statistics Save wrote.
func LoadStats(path string) (*Stats, error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	s := &Stats{layers: map[int]*LayerStats{}}
	f64 := func(name string) ([]float64, []int, error) {
		sec, t, err := f.Section(name)
		if err != nil {
			return nil, nil, err
		}
		if t.DType != "F64" {
			return nil, nil, fmt.Errorf("experts: %s is %s, not F64", name, t.DType)
		}
		v := make([]float64, sec.Size()/8)
		if err := binary.Read(sec, binary.LittleEndian, v); err != nil {
			return nil, nil, err
		}
		return v, t.Shape, nil
	}
	for _, name := range f.Names() {
		var l int
		if _, err := fmt.Sscanf(name, "%d.n", &l); err != nil || name != fmt.Sprintf("%d.n", l) {
			continue
		}
		ls := &LayerStats{}
		var in, act []int
		if ls.N, _, err = f64(name); err == nil {
			if ls.In, in, err = f64(fmt.Sprintf("%d.in", l)); err == nil {
				ls.Act, act, err = f64(fmt.Sprintf("%d.act", l))
			}
		}
		if err != nil {
			return nil, fmt.Errorf("experts: %s: %w", path, err)
		}
		s.hidden, s.inter = in[1], act[1]
		s.layers[l] = ls
	}
	if len(s.layers) == 0 {
		return nil, fmt.Errorf("experts: %s holds no statistics", path)
	}
	return s, nil
}

// prior is the rows of the layer's mean that Weights adds to an expert's own, so that an expert
// run on a few rows does not weigh its columns by them alone.
const prior = 8

// Weights are the columns' weights of expert e's gate and up (hidden) and down (inter) products:
// the mean square of each column's inputs, with prior rows of the layer's mean over all its
// experts added; nil when the layer has none.
func (ls *LayerStats) Weights(e int) (gate, down []float32) {
	if ls == nil {
		return nil, nil
	}
	E := len(ls.N)
	H, I := len(ls.In)/E, len(ls.Act)/E
	var rows float64
	for _, n := range ls.N {
		rows += n
	}
	if rows == 0 {
		return nil, nil
	}
	mean := func(v []float64, n, i int) float64 {
		var s float64
		for x := range E {
			s += v[x*n+i]
		}
		return s / rows
	}
	gate, down = make([]float32, H), make([]float32, I)
	for i := range gate {
		gate[i] = float32((ls.In[e*H+i] + prior*mean(ls.In, H, i)) / (ls.N[e] + prior))
	}
	for i := range down {
		down[i] = float32((ls.Act[e*I+i] + prior*mean(ls.Act, I, i)) / (ls.N[e] + prior))
	}
	return gate, down
}
