package main

import (
	"bytes"
	"encoding/json"
	"log"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// f35QDQ writes into out a release (dir's) whose projections are what FastFlowLM's Qwen3.5-4B
// overlay computes with: each q4_k (alpha, beta q8_0) quantized and back, the LM head untied in q4_k,
// for a CPU reference of the quantization alone (tools/ref/forced_logits.py on out).
func f35QDQ(dir, out string) {
	if err := os.MkdirAll(out, 0o755); err != nil {
		log.Fatal(err)
	}
	idx, err := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json"))
	if err != nil {
		log.Fatal(err)
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	json.Unmarshal(idx, &ix)
	files := map[string]*safetensors.File{}
	var ts []safetensors.Out
	wm := map[string]string{}
	for name, file := range ix.WeightMap {
		if strings.Contains(name, "visual") || strings.HasPrefix(name, "mtp.") {
			continue
		}
		f, ok := files[file]
		if !ok {
			if f, err = safetensors.Open(filepath.Join(dir, file)); err != nil {
				log.Fatal(err)
			}
			files[file] = f
		}
		t, _ := f.Lookup(name)
		w, err := f.Float32(name)
		if err != nil {
			log.Fatal(err)
		}
		short := name[strings.LastIndex(name, "layers.")+1:]
		if strings.HasSuffix(name, "embed_tokens.weight") {
			lm := flmdec.F35QDQ(w, t.Shape[0], t.Shape[1], "q4k")
			ts = append(ts, out32("lm_head.weight", t.Shape, lm))
			wm["lm_head.weight"] = "model.safetensors"
		} else if strings.HasSuffix(name, "_proj.weight") || strings.HasSuffix(name, "in_proj_qkv.weight") {
			f := "q4k"
			if strings.HasSuffix(name, "in_proj_a.weight") || strings.HasSuffix(name, "in_proj_b.weight") {
				f = "q8"
			}
			w = flmdec.F35QDQ(w, t.Shape[0], t.Shape[1], f)
		}
		_ = short
		ts = append(ts, out32(name, t.Shape, w))
		wm[name] = "model.safetensors"
	}
	if err := safetensors.Write(filepath.Join(out, "model.safetensors"), ts, nil); err != nil {
		log.Fatal(err)
	}
	b, _ := json.Marshal(map[string]any{"weight_map": wm})
	os.WriteFile(filepath.Join(out, "model.safetensors.index.json"), b, 0o644)
	cfg, _ := os.ReadFile(filepath.Join(dir, "config.json"))
	var c map[string]any
	json.Unmarshal(cfg, &c)
	c["tie_word_embeddings"] = false
	if tc, ok := c["text_config"].(map[string]any); ok {
		tc["tie_word_embeddings"] = false
	}
	cb, _ := json.MarshalIndent(c, "", "  ")
	os.WriteFile(filepath.Join(out, "config.json"), cb, 0o644)
	for _, f := range []string{"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"} {
		if b, err := os.ReadFile(filepath.Join(dir, f)); err == nil {
			os.WriteFile(filepath.Join(out, f), b, 0o644)
		}
	}
}

func out32(name string, shape []int, w []float32) safetensors.Out {
	var buf bytes.Buffer
	for _, v := range w {
		u := uint32FromF(v)
		buf.Write([]byte{byte(u >> 16), byte(u >> 24)})
	}
	return safetensors.Out{Name: name, DType: "BF16", Shape: shape, Size: int64(buf.Len()), Data: &buf}
}

func uint32FromF(v float32) uint32 {
	u := math.Float32bits(v)
	return u + 0x7FFF + (u>>16)&1
}
