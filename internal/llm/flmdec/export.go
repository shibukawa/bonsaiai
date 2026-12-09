package flmdec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// ExportDir is the directory of an IRON export that holds what the overlay's decode steps read
// beside the export's own experts' tables (WriteExport).
const ExportDir = "flm"

// hostFile is the export's file of the tensors the host parts read (WriteExport).
const hostFile = "host.safetensors"

// ExportVersion is the layout of WriteExport's files, in the directory's file "version": 2 since
// the attention layers' projection is planned 4 units a group (NewLayout: the prefill overlay's
// shim DMA streams no other), which moved its units in the layers' buffers.
const ExportVersion = 2

// CheckExport says whether dir holds WriteExport's files of this layout.
func CheckExport(dir string) error {
	b, err := os.ReadFile(filepath.Join(dir, "version"))
	if err != nil {
		return fmt.Errorf("flmdec: %s holds the overlay's files of a layout before version %d (no version file): made again by the export's finish", dir, ExportVersion)
	}
	if v := strings.TrimSpace(string(b)); v != strconv.Itoa(ExportVersion) {
		return fmt.Errorf("flmdec: %s holds the overlay's files of layout %s, not %d", dir, v, ExportVersion)
	}
	return nil
}

// WriteExport writes into dir what a decode step on the overlay reads that the IRON export of
// the same release does not hold: each layer's buffer (layerNN.bin), the final mixer's and the LM
// head's (head.bin, lm.bin), the device images Load reads in place of making them, and the
// tensors of the host parts (host.safetensors: the norms, injections, the shared expert's gate,
// the Gated DeltaNet's convolution and decay, the attention's norms, the n-gram block, the token
// embeddings) with the release's config.json and an index, a checkpoint OpenCheckpoint opens. The
// experts are the export's (Load's Experts: iron_moep's q4kf tables, the same units).
func WriteExport(dir, release string) error {
	ck, err := OpenCheckpoint(release)
	if err != nil {
		return err
	}
	defer ck.Close()
	c := ck.Config
	l, err := NewLayout(c)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	write := func(name string, size int, mk func(b []byte) error) error {
		b := make([]byte, size)
		if err := mk(b); err != nil {
			return fmt.Errorf("flmdec: %s: %w", name, err)
		}
		return writeFile(filepath.Join(dir, name), b)
	}
	for i := 0; i < c.NumLayers; i++ {
		size := l.AttnBytes
		if c.IsLinear(i) {
			size = l.GDNBytes
		}
		if err := write(fmt.Sprintf("layer%02d.bin", i), size, func(b []byte) error { return l.LayerImage(ck, i, b) }); err != nil {
			return err
		}
	}
	head, lm := make([]byte, l.HeadBytes), make([]byte, l.LMBytes)
	if err := l.HeadImages(ck, head, lm); err != nil {
		return err
	}
	if err := writeFile(filepath.Join(dir, "head.bin"), head); err != nil {
		return err
	}
	if err := writeFile(filepath.Join(dir, "lm.bin"), lm); err != nil {
		return err
	}
	// the host's tensors as the release has them
	var outs []safetensors.Out
	wm := map[string]string{}
	for _, name := range hostTensors(c) {
		full := c.Prefix + name
		f, ok := ck.files[full]
		if !ok {
			return fmt.Errorf("flmdec: the release has no %s", full)
		}
		t, _ := f.Lookup(full)
		b, err := f.Map(full)
		if err != nil {
			return err
		}
		outs = append(outs, safetensors.Out{Name: full, DType: t.DType, Shape: t.Shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
		wm[full] = hostFile
	}
	if err := safetensors.Write(filepath.Join(dir, hostFile), outs, nil); err != nil {
		return err
	}
	idx, err := json.Marshal(map[string]any{"weight_map": wm})
	if err != nil {
		return err
	}
	if err := writeFile(filepath.Join(dir, "model.safetensors.index.json"), idx); err != nil {
		return err
	}
	cfg, err := os.ReadFile(filepath.Join(release, "config.json"))
	if err != nil {
		return err
	}
	if err := writeFile(filepath.Join(dir, "config.json"), cfg); err != nil {
		return err
	}
	return writeFile(filepath.Join(dir, "version"), []byte(strconv.Itoa(ExportVersion)+"\n"))
}

// hostTensors are the names (after the config's prefix) of the tensors the host parts read
// (Load's hostLayer, newPLE, newGDNHost, newAttnHost, the final mixer's norm, the embeddings).
func hostTensors(cfg *qwen4.Config) []string {
	var out []string
	for i := 0; i < cfg.NumLayers; i++ {
		p := fmt.Sprintf("layers.%d.", i)
		out = append(out, p+"attn_hyper_connection.hc_norm.weight", p+"mlp_hyper_connection.hc_norm.weight",
			p+"attn_hyper_connection.block_inject_weight.weight", p+"mlp_hyper_connection.block_inject_weight.weight",
			p+"mlp.shared_expert_gate.weight")
		if cfg.IsLinear(i) {
			out = append(out, p+"linear_attn.conv1d.weight", p+"linear_attn.A_log", p+"linear_attn.dt_bias")
		} else {
			out = append(out, p+"self_attn.q_norm.weight", p+"self_attn.k_norm.weight")
		}
	}
	p := fmt.Sprintf("layers.%d.ple.", cfg.PLELayerIDs[0]-1)
	for _, n := range []string{"key_proj.weight", "value_proj.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight", "conv1d.weight"} {
		out = append(out, p+n)
	}
	return append(out, "hyper_connection_mixer.hc_norm.weight", "embed_tokens.weight")
}

func writeFile(path string, b []byte) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// TablesBytes are the bytes of a layer's gate | up and down tables of experts routed experts in
// the overlay's units with the shared expert's place after them (iron_qwen35's q4kf tables).
func TablesBytes(experts int) (gu, dn int) {
	return (experts + 1) * 2 * GUHalf, (experts + 1) * 2 * DNHalf
}

// TakesExport says whether the IRON export in dir has its experts' tables in the overlay's units
// (its manifest's decode version's layer 0 tables of TablesBytes): what WriteExport's files go with.
func TakesExport(dir string, experts int) (bool, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return false, err
	}
	var man struct {
		Versions map[string]struct {
			Buffers map[string]struct {
				Bytes int `json:"bytes"`
			} `json:"buffers"`
		} `json:"versions"`
	}
	if err := json.Unmarshal(raw, &man); err != nil {
		return false, err
	}
	b := man.Versions["decode"].Buffers
	gu, dn := TablesBytes(experts)
	return b["model.layers.0.mlp.gu"].Bytes == gu && b["model.layers.0.mlp.down"].Bytes == dn, nil
}

// ReadConfig is the Qwen4 config.json in dir.
func ReadConfig(dir string) (*qwen4.Config, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	return qwen4.ParseConfig(raw)
}
