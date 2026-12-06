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
