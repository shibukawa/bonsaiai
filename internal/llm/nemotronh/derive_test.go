package nemotronh

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// writeRelease writes the tiny model's weights (tiny) as a release in two shards with its index
// and config.json, every tensor in F32.
func writeRelease(t *testing.T, c *Config, w llm.Synthetic) string {
	t.Helper()
	dir := t.TempDir()
	var names []string
	for n := range w {
		names = append(names, n)
	}
	sort.Strings(names)
	shards := [2][]safetensors.Out{}
	wm := map[string]string{}
	for i, n := range names {
		v, shape, err := w.Get(n)
		if err != nil {
			t.Fatal(err)
		}
		b := make([]byte, 4*len(v))
		for j, x := range v {
			binary.LittleEndian.PutUint32(b[4*j:], math.Float32bits(x))
		}
		shards[i%2] = append(shards[i%2], safetensors.Out{Name: n, DType: "F32", Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
		wm[n] = fmt.Sprintf("model-%05d-of-00002.safetensors", i%2+1)
	}
	for i, s := range shards {
		if err := safetensors.Write(filepath.Join(dir, fmt.Sprintf("model-%05d-of-00002.safetensors", i+1)), s, nil); err != nil {
			t.Fatal(err)
		}
	}
	ib, _ := json.Marshal(map[string]any{"weight_map": wm})
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), ib, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tinyJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// mxWeights are w with the tensors round has rounded to MXFP4.
type mxWeights struct {
	llm.Synthetic
	vals map[string][]float32
}

func (m mxWeights) round(t *testing.T, name string, cols int) {
	v, _, err := m.Synthetic.Get(name)
	if err != nil {
		t.Fatal(err)
	}
	b, s := make([]byte, len(v)/2), make([]byte, len(v)/32)
	out := make([]float32, len(v))
	for r := 0; r < len(v)/cols; r++ {
		o := r * cols
		mxfp4.Encode(b[o/2:(o+cols)/2], s[o/32:(o+cols)/32], v[o:o+cols])
		mxfp4.Dequantize(out[o:o+cols], b[o/2:(o+cols)/2], s[o/32:(o+cols)/32])
	}
	m.vals[name] = out
}

func (m mxWeights) Get(name string) ([]float32, []int, error) {
	v, shape, err := m.Synthetic.Get(name)
	if r, ok := m.vals[name]; ok {
		v = r
	}
	return v, shape, err
}

// The derived checkpoint holds the release's tensors as they are but for the routed experts,
// which the host runs from it in MXFP4 (HostExperts, ActReLU2) as the release's experts do in
// float64 (but for MXFP4's rounding); the routers' correction bias is the choice's. The release
// read for a lowbit pack (LowbitRows) gives the experts' rows as they are.
func TestDeriveMXFP4(t *testing.T) {
	c, w := tiny(t)
	rel := writeRelease(t, c, w)
	out := t.TempDir()
	if err := DeriveMXFP4(qwen35.DirSource(rel), "test", out, io.Discard); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(out, "config.json"))
	if err != nil || !qwen35.IsDerived(raw) {
		t.Fatalf("config.json: derived %v, %v", qwen35.IsDerived(raw), err)
	}
	dw, err := llm.OpenWeights(filepath.Join(out, "model.safetensors.index.json"), Arch)
	if err != nil {
		t.Fatal(err)
	}
	defer dw.Close()
	for name := range c.Tensors() {
		got, _, err := dw.Get(name)
		if err != nil {
			t.Fatal(err)
		}
		want, _, _ := w.Get(name)
		if !slices.Equal(got, want) {
			t.Errorf("%s is not the release's", name)
		}
	}
	rec := &experts.HostRecord{Checkpoint: filepath.Join(out, "model.safetensors.index.json"), Layers: map[int]experts.MXFP4{}, Act: c.ExpertAct()}
	for _, l := range c.RoutedLayers() {
		rec.Layers[l] = c.HostExperts(l)
	}
	h, err := experts.OpenHostWith(rec, c.ExpertShape(), experts.Placement{Unwired: true})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	H := c.HiddenSize
	for _, l := range c.RoutedLayers() {
		want, _, _ := w.Get(c.ExpertNames(l).Bias)
		if got := h.ChoiceBias(l); !slices.Equal(got, want) {
			t.Errorf("layer %d: choice bias %v, want %v", l, got, want)
		}
		x := make([]float32, H)
		x64 := make([]float64, H)
		for j := range x {
			x[j] = float32(math.Sin(float64(j+l))) * 2
			x64[j] = float64(x[j])
		}
		idx, wt := []int{5, 2}, []float32{1.5, 1}
		got := [][]float32{make([]float32, H)}
		if err := h.Run(l, [][]float32{x}, [][]int{idx}, [][]float32{wt}, got); err != nil {
			t.Fatal(err)
		}
		// against the release's experts rounded to MXFP4: what is left is the host's 8 bit
		// activations
		mw := mxWeights{w, map[string][]float32{}}
		n := c.ExpertNames(l)
		for _, e := range idx {
			mw.round(t, n.Up(e), H)
			mw.round(t, n.Down(e), c.MoEIntermediate)
		}
		ref := refExperts(t, c, mw, l, x64, idx, []float64{1.5, 1})
		if e := relErr64(got[0], [][]float64{ref}, H); e > 0.03 {
			t.Errorf("layer %d: the host's experts %.3f off the release's in MXFP4", l, e)
		}
	}
	rows, err := OpenRelease(qwen35.DirSource(rel))
	if err != nil {
		t.Fatal(err)
	}
	l := c.RoutedLayers()[1]
	up, dn := make([]float32, c.MoEIntermediate*H), make([]float32, H*c.MoEIntermediate)
	if err := rows.GateUp(l, 3, up); err != nil {
		t.Fatal(err)
	}
	if err := rows.Down(l, 3, dn); err != nil {
		t.Fatal(err)
	}
	wu, _, _ := w.Get(c.ExpertNames(l).Up(3))
	wd, _, _ := w.Get(c.ExpertNames(l).Down(3))
	if !slices.Equal(up, wu) || !slices.Equal(dn, wd) {
		t.Error("the release's rows are not its experts'")
	}
}
