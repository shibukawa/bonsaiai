package ggmldec

import (
	"encoding/binary"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// TestViTP0 times a ViT's vision tower of random weights on HTP0 (SigLIP's graph): VITP0_LAYERS
// layers of VITP0_HIDDEN over VITP0_TOKENS tokens, to judge a port before writing it (DINOv2's
// for DA3 and MoGe-2: 139 ms for ViT-L over 1297 tokens against QNN's 330-400).
func TestViTP0(t *testing.T) {
	if os.Getenv(ggml.EnvDir) == "" || os.Getenv("VITP0") == "" {
		t.Skip("VITP0 or " + ggml.EnvDir + " not set")
	}
	layers, d, n := envInt("VITP0_LAYERS", 24), envInt("VITP0_HIDDEN", 1024), envInt("VITP0_TOKENS", 1297)
	heads, ff, pin := max(d/envInt("VITP0_HEADDIM", 64), 1), 4*d, 640
	path := filepath.Join(t.TempDir(), "vit.gguf")
	var w gguf.Writer
	w.KV("general.architecture", SiglipArch)
	w.KV(SiglipArch+".logit_scale", float32(1))
	w.KV(SiglipArch+".logit_bias", float32(0))
	rng := rand.New(rand.NewPCG(1, 2))
	add := func(name string, shape ...int) {
		n := 1
		for _, s := range shape {
			n *= s
		}
		typ := gguf.F32
		if len(shape) == 2 && shape[1]%32 == 0 && shape[0] > 1 && name != "vision_model.embeddings.position_embedding.weight" {
			typ = gguf.Q8_0
		}
		w.Tensor(name, shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
			x := make([]float32, n)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.02)
			}
			if typ == gguf.Q8_0 {
				_, err := o.Write(ggml.QuantizeQ8_0(x))
				return err
			}
			return binary.Write(o, binary.LittleEndian, x)
		})
	}
	p := "vision_model."
	add(p+"embeddings.patch_embedding.weight", d, pin)
	add(p+"embeddings.patch_embedding.bias", d)
	add(p+"embeddings.position_embedding.weight", n, d)
	for il := range layers {
		l := fmt.Sprintf("%sencoder.layers.%d.", p, il)
		for _, nm := range []string{"layer_norm1", "layer_norm2"} {
			add(l+nm+".weight", d)
			add(l+nm+".bias", d)
		}
		for _, nm := range []string{"q_proj", "k_proj", "v_proj", "out_proj"} {
			add(l+"self_attn."+nm+".weight", d, d)
			add(l+"self_attn."+nm+".bias", d)
		}
		add(l+"mlp.fc1.weight", ff, d)
		add(l+"mlp.fc1.bias", ff)
		add(l+"mlp.fc2.weight", d, ff)
		add(l+"mlp.fc2.bias", d)
	}
	add(p+"post_layernorm.weight", d)
	add(p+"post_layernorm.bias", d)
	for _, nm := range []string{"k_proj", "v_proj", "out_proj"} {
		add(siglipHead+nm+".weight", d, d)
		add(siglipHead+nm+".bias", d)
	}
	add(siglipHeadQuery, d)
	add(p+"head.layernorm.weight", d)
	add(p+"head.layernorm.bias", d)
	add(p+"head.mlp.fc1.weight", ff, d)
	add(p+"head.mlp.fc1.bias", ff)
	add(p+"head.mlp.fc2.weight", d, ff)
	add(p+"head.mlp.fc2.bias", d)
	add(SiglipTokenTable, 32, 64)
	if err := w.Write(path); err != nil {
		t.Fatal(err)
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	dv, _ := l.DeviceByName("HTP0")
	be, err := l.Open(dv)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close(be)
	tw := SiglipTower{Hidden: d, Heads: heads, Layers: layers, Eps: 1e-6}
	m, err := OpenSiglip(l, be, path, SiglipConfig{Vision: tw, Text: tw, Patches: n, PatchIn: pin, TextLen: 64, Labels: 1, Projection: d, Vocab: 32})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	in := make([]float32, n*pin)
	for i := range in {
		in[i] = float32(rng.NormFloat64())
	}
	for i := range 4 {
		t0 := time.Now()
		if _, err := m.Image(in); err != nil {
			t.Fatal(err)
		}
		v, _ := m.Splits()
		t.Logf("run %d: %d layers of %d over %d tokens in %v (splits %d)", i, layers, d, n, time.Since(t0), v)
	}
}
