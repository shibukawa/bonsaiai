package qwen4

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// tinyRelease writes the tiny model (tinyJSON) as its release would be: every tensor in bf16 in
// two files with an index, the experts fused, the n-gram table in shards with its buffers, the
// vision encoder's and the MTP layer's tensors, and the compatible tokenizer.
func tinyRelease(t *testing.T) (dir string, c *Config) {
	t.Helper()
	return writeRelease(t, []byte(tinyJSON))
}

// writeRelease writes the model of config.json raw as its release would be (tinyRelease), its
// weights synthetic (llm.NewSynthetic) in bf16.
func writeRelease(t *testing.T, raw []byte) (dir string, c *Config) {
	t.Helper()
	c, err := ParseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(c)
	E, H, I := c.NumExperts, c.HiddenSize, c.MoEIntermediate
	for l := range c.NumLayers {
		x := c.layer(l) + "mlp.experts."
		w[x+"gate_up_proj"] = []int{E, 2 * I, H}
		w[x+"down_proj"] = []int{E, H, I}
	}
	g, err := c.NGram()
	if err != nil {
		t.Fatal(err)
	}
	dim := c.NGramHeadDim()
	p := c.layer(c.NGramLayer()) + "ple.ple_embedding."
	extra := map[string][]int{
		p + "ngram_embedding.shard_0.weight": {int(g.TableRows) / 2, dim},
		p + "ngram_embedding.shard_1.weight": {int(g.TableRows) / 2, dim},
		"model.visual.patch_embed.weight":    {4, 4},
		"mtp.fc_hidden.weight":               {4, 4},
	}
	for k, v := range extra {
		w[k] = v
	}
	if c.MTPLayers > 0 {
		// the multi-token prediction layer whole, its experts fused as a layer's
		m, err := ParseMTP(raw)
		if err != nil {
			t.Fatal(err)
		}
		for k, v := range m.Tensors() {
			w[k] = v
		}
		x := m.c.layer(0) + "mlp.experts."
		w[x+"gate_up_proj"] = []int{E, 2 * I, H}
		w[x+"down_proj"] = []int{E, H, I}
	}
	bf16 := func(v []float32) []byte {
		var b []byte
		for _, x := range v {
			b = binary.LittleEndian.AppendUint16(b, uint16(math.Float32bits(x)>>16))
		}
		return b
	}
	dir = t.TempDir()
	files := map[string][]safetensors.Out{}
	wm := map[string]string{}
	for i, name := range w.Names() {
		v, shape, _ := w.Get(name)
		f := []string{"model-1.safetensors", "model-2.safetensors"}[i%2]
		b := bf16(v)
		files[f] = append(files[f], safetensors.Out{Name: name, DType: "BF16", Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
		wm[name] = f
	}
	i64 := func(v []int64) []byte {
		var b []byte
		for _, x := range v {
			b = binary.LittleEndian.AppendUint64(b, uint64(x))
		}
		return b
	}
	for name, v := range map[string][]int64{"layer_multipliers": g.Multipliers, "ngram_heads_vocab_sizes": g.Sizes, "ngram_heads_offsets": g.Offsets} {
		b := i64(v)
		files["model-1.safetensors"] = append(files["model-1.safetensors"], safetensors.Out{Name: p + name, DType: "I64", Shape: []int{len(v)}, Size: int64(len(b)), Data: bytes.NewReader(b)})
		wm[p+name] = "model-1.safetensors"
	}
	for f, ts := range files {
		if err := safetensors.Write(filepath.Join(dir, f), ts, nil); err != nil {
			t.Fatal(err)
		}
	}
	idx, _ := json.Marshal(map[string]any{"weight_map": wm})
	os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), idx, 0o644)
	os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644)
	os.MkdirAll(filepath.Join(dir, "tokenizer-compat"), 0o755)
	os.WriteFile(filepath.Join(dir, "tokenizer-compat", "tokenizer.json"), []byte(`{"compat": true}`), 0o644)
	return dir, c
}

func TestDeriveMXFP4(t *testing.T) {
	src, c := tinyRelease(t)
	out := filepath.Join(t.TempDir(), "derived")
	var log bytes.Buffer
	if err := DeriveMXFP4(qwen35.DirSource(src), "test", out, &log); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(out, "config.json"))
	if err != nil || !IsDerived(raw) {
		t.Fatalf("config.json: %v", err)
	}
	if b, _ := os.ReadFile(filepath.Join(out, "tokenizer.json")); string(b) != `{"compat": true}` {
		t.Errorf("tokenizer.json is %q, the compatible tokenizer's expected", b)
	}
	tab, err := OpenNGramTable(filepath.Join(out, NGramFile), c)
	if err != nil {
		t.Fatal(err)
	}
	tab.Close()
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	b, _ := os.ReadFile(filepath.Join(out, "model.safetensors.index.json"))
	json.Unmarshal(b, &ix)
	for name := range ix.WeightMap {
		if strings.Contains(name, "ple_embedding") || strings.HasPrefix(name, "model.visual.") || strings.HasPrefix(name, "mtp.") {
			t.Errorf("%s was kept", name)
		}
	}
	// every tensor the programs read is there, and a layer's experts as MXFP4
	for name := range c.Tensors() {
		if _, ok := ix.WeightMap[name]; !ok {
			t.Errorf("%s is missing", name)
		}
	}
	l := 2
	e := c.layer(l) + "mlp.experts."
	f, err := safetensors.Open(filepath.Join(out, ix.WeightMap[e+"gate_up_proj_blocks"]))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	blocks, _ := f.Bytes(e + "gate_up_proj_blocks")
	scales, _ := f.Bytes(e + "gate_up_proj_scales")
	// expert 5's up row 3 is row 7 (2*3+1); the release's row I+3 of gate_up_proj, in bf16
	_, w := tiny(t)
	gu, _, _ := w.Get(e + "gate_up_proj")
	E, H, I := c.NumExperts, c.HiddenSize, c.MoEIntermediate
	_ = E
	row := make([]float32, H)
	for j := range H {
		row[j] = math.Float32frombits(math.Float32bits(gu[(5*2*I+I+3)*H+j]) &^ 0xffff)
	}
	wb, eb := make([]byte, H/2), make([]byte, H/32)
	mxfp4.Encode(wb, eb, row)
	o := (5*2*I + 7) * H
	if !slices.Equal(blocks[o/2:(o+H)/2], wb) || !slices.Equal(scales[o/32:(o+H)/32], eb) {
		t.Errorf("expert 5's up row 3 is not row 7 of the MXFP4 tensor")
	}
	// a second run leaves the files as they are
	log.Reset()
	if err := DeriveMXFP4(qwen35.DirSource(src), "test", out, &log); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(log.String(), "there already") {
		t.Errorf("the second run wrote again: %s", log.String())
	}
}

// The multi-token prediction layer of a release is written beside a derived checkpoint as a file
// of its own (DeriveMTP): its tensors, its experts in MXFP4, and the output layer it shares.
// The layer's parts are built from that file alone, and the checkpoint derived from the same
// release (DeriveMXFP4) does not name the layer.
func TestDeriveMTP(t *testing.T) {
	raw := []byte(tinyMTPJSON)
	src, c := writeRelease(t, raw)
	m, err := ParseMTP(raw)
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	var log bytes.Buffer
	if err := DeriveMTP(qwen35.DirSource(src), out, &log); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(out, MTPFile)
	f, err := safetensors.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	has := map[string]bool{}
	for _, n := range f.Names() {
		has[n] = true
		if !strings.HasPrefix(n, mtpPrefix) && n != m.Head() {
			t.Errorf("%s holds %s, not the layer's", MTPFile, n)
		}
	}
	for name := range m.Tensors() {
		if name != m.Embedding() && !has[name] {
			t.Errorf("%s is missing", name)
		}
	}
	e := m.HostExperts(0)
	E, H, I := c.NumExperts, c.HiddenSize, c.MoEIntermediate
	for name, size := range map[string]int{e.GateUpBlocks: E * 2 * I * H / 2, e.GateUpScales: E * 2 * I * H / 32, e.DownBlocks: E * H * I / 2, e.DownScales: E * H * I / 32} {
		if b, err := f.Bytes(name); err != nil || len(b) != size {
			t.Errorf("%s: %d bytes, want %d (%v)", name, len(b), size, err)
		}
	}
	if has[m.c.layer(0)+"mlp.experts.gate_up_proj"] {
		t.Error("the layer's experts were kept as the release has them")
	}
	f.Close()
	// the layer's parts are built from the file
	w, err := llm.OpenWeights(path, MTPArch)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	if parts := partsOf(t, m, w, llm.Options{Seq: 2, Cache: 8, LastRow: true, Hidden: true, Format: "fp16"}); len(parts) != 2 {
		t.Errorf("%d parts built from %s, want 2", len(parts), MTPFile)
	}
	// a second run leaves the file as it is
	before, _ := os.Stat(path)
	if err := DeriveMTP(qwen35.DirSource(src), out, &log); err != nil {
		t.Fatal(err)
	}
	if after, _ := os.Stat(path); !after.ModTime().Equal(before.ModTime()) {
		t.Error("the second run wrote the file again")
	}
	// the derived checkpoint of the release names none of the layer's tensors
	derived := filepath.Join(t.TempDir(), "derived")
	if err := DeriveMXFP4(qwen35.DirSource(src), "test", derived, &log); err != nil {
		t.Fatal(err)
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	b, _ := os.ReadFile(filepath.Join(derived, "model.safetensors.index.json"))
	json.Unmarshal(b, &ix)
	for name := range ix.WeightMap {
		if strings.HasPrefix(name, mtpPrefix) {
			t.Errorf("the derived checkpoint kept %s", name)
		}
	}
	// a release without the layer is refused
	plain, _ := tinyRelease(t)
	if err := DeriveMTP(qwen35.DirSource(plain), t.TempDir(), &log); err == nil {
		t.Error("the layer of a release without one was written")
	}
}
