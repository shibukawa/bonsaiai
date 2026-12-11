package gptoss

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// unpack is what Transformers writes of an experts tensor in MXFP4 (rows of cols values):
// its values in bf16, transposed (cols by rows).
func unpack(w, e []byte, rows, cols int) []byte {
	v := make([]float32, rows*cols)
	mxfp4.Dequantize(v, w, e)
	raw := make([]byte, 2*rows*cols)
	for r := range rows {
		for j := range cols {
			binary.LittleEndian.PutUint16(raw[2*(j*rows+r):], uint16(math.Float32bits(v[r*cols+j])>>16))
		}
	}
	return raw
}

func randomMXFP4(rng *rand.Rand, rows, cols int) (w, e []byte) {
	w, e = make([]byte, rows*cols/2), make([]byte, rows*cols/mxfp4.Block)
	for i := range w {
		w[i] = byte(rng.UintN(256))
	}
	for i := range e {
		e[i] = byte(110 + rng.UintN(20)) // scales about the release's: 2^-17 to 2^2
	}
	// blocks of small values and of zeros, where OCP's rule for the scale gives another one
	for b := 0; b < len(e); b += 7 {
		for j := range 16 {
			w[16*b+j] &= 0x11 // codes 0 and 1: 0 and 0.5
		}
	}
	for b := 3; b < len(e); b += 11 {
		clear(w[16*b : 16*b+16])
	}
	return w, e
}

// TestEncodeTransposedRoundTrip: an experts tensor of the release, unpacked as Transformers
// unpacks it, packs back to the same values.
func TestEncodeTransposedRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	rows, cols := 64, 96
	w, e := randomMXFP4(rng, rows, cols)
	raw := unpack(w, e, rows, cols)
	w2, e2 := make([]byte, len(w)), make([]byte, len(e))
	EncodeTransposed(w2, e2, raw, "BF16", rows, cols)
	want, got := make([]float32, rows*cols), make([]float32, rows*cols)
	mxfp4.Dequantize(want, w, e)
	mxfp4.Dequantize(got, w2, e2)
	for i := range want {
		if want[i] != got[i] {
			t.Fatalf("value %d (row %d, column %d): %g, want %g", i, i/cols, i%cols, got[i], want[i])
		}
	}
}

func testConfig(quant bool) []byte {
	c := map[string]any{
		"model_type": "gpt_oss", "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2,
		"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "num_local_experts": 4, "num_experts_per_tok": 2,
		"vocab_size": 128, "max_position_embeddings": 256, "sliding_window": 16,
		"layer_types": []string{"sliding_attention", "full_attention"},
	}
	if quant {
		c["quantization_config"] = map[string]any{"quant_method": "mxfp4"}
	}
	b, _ := json.Marshal(c)
	return b
}

// TestDeriveMXFP4: a checkpoint with its experts unpacked becomes one with the release's
// tensors, the experts' values as they were and the other tensors copied.
func TestDeriveMXFP4(t *testing.T) {
	if !ExpertsUnpacked(testConfig(false)) || ExpertsUnpacked(testConfig(true)) {
		t.Fatal("ExpertsUnpacked: a config without quantization_config is unpacked, one with it is not")
	}
	c, err := ParseConfig(testConfig(false))
	if err != nil {
		t.Fatal(err)
	}
	E, H, I := c.NumExperts, c.HiddenSize, c.IntermediateSize
	rng := rand.New(rand.NewPCG(3, 4))
	src, out := t.TempDir(), filepath.Join(t.TempDir(), "derived")
	type packed struct{ w, e []byte }
	want := map[string]packed{}
	var ts []safetensors.Out
	add := func(name, dtype string, shape []int, b []byte) {
		ts = append(ts, safetensors.Out{Name: name, DType: dtype, Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
	}
	router := make([]byte, 2*E*H)
	for i := range router {
		router[i] = byte(rng.UintN(256))
	}
	for l := range c.NumLayers {
		p := "model.layers." + string(rune('0'+l)) + ".mlp."
		for _, x := range []struct {
			name       string
			rows, cols int
		}{{"gate_up_proj", 2 * I, H}, {"down_proj", H, I}} {
			var raw, ws, es []byte
			for range E {
				w, e := randomMXFP4(rng, x.rows, x.cols)
				raw, ws, es = append(raw, unpack(w, e, x.rows, x.cols)...), append(ws, w...), append(es, e...)
			}
			add(p+"experts."+x.name, "BF16", []int{E, x.cols, x.rows}, raw)
			want[p+"experts."+x.name] = packed{ws, es}
		}
		add(p+"router.weight", "BF16", []int{E, H}, router)
	}
	if err := safetensors.Write(filepath.Join(src, "model.safetensors"), ts, nil); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(src, "config.json"), testConfig(false), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(src, "tokenizer.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	for range 2 { // the second time every file is there already
		if err := DeriveMXFP4(qwen35.DirSource(src), src, out, os.Stderr); err != nil {
			t.Fatal(err)
		}
	}
	raw, err := os.ReadFile(filepath.Join(out, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if ExpertsUnpacked(raw) || !IsDerived(raw) {
		t.Errorf("the derived config.json: unpacked %v, derived %v", ExpertsUnpacked(raw), IsDerived(raw))
	}
	if _, err := ParseConfig(raw); err != nil {
		t.Errorf("the derived config.json: %v", err)
	}
	if _, err := os.Stat(filepath.Join(out, "tokenizer.json")); err != nil {
		t.Error(err)
	}
	for l := range c.NumLayers {
		f, err := safetensors.Open(filepath.Join(out, "model-layer-0"+string(rune('0'+l))+".safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		p := "model.layers." + string(rune('0'+l)) + ".mlp."
		names := f.Names()
		slices.Sort(names)
		if w := []string{p + "experts.down_proj_blocks", p + "experts.down_proj_scales", p + "experts.gate_up_proj_blocks", p + "experts.gate_up_proj_scales", p + "router.weight"}; !slices.Equal(names, w) {
			t.Errorf("layer %d: tensors %v, want %v", l, names, w)
		}
		for _, x := range []string{"gate_up_proj", "down_proj"} {
			gw, err1 := f.Bytes(p + "experts." + x + "_blocks")
			ge, err2 := f.Bytes(p + "experts." + x + "_scales")
			if err1 != nil || err2 != nil {
				t.Fatal(err1, err2)
			}
			ww := want[p+"experts."+x]
			a, b := make([]float32, len(ww.w)*2), make([]float32, len(gw)*2)
			mxfp4.Dequantize(a, ww.w, ww.e)
			mxfp4.Dequantize(b, gw, ge)
			if !slices.Equal(a, b) {
				t.Errorf("layer %d %s: the values are not those packed", l, x)
			}
		}
		if b, err := f.Bytes(p + "router.weight"); err != nil || !slices.Equal(b, router) {
			t.Errorf("layer %d: the router's weight is not copied (%v)", l, err)
		}
		f.Close()
	}
}
