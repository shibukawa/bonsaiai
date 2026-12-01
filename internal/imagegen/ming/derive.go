// Package ming runs inclusionAI's Ming-Image-0.2-Design on Apple's Neural Engine. For now its
// language model (Ling, bailing_moe_v2) alone, as the image model's text encoder
// (internal/imagegen/ming/mil): the programs of its layers on the Neural Engine and its experts
// on the CPU in MXFP4, from a checkpoint derived from Ming's mllm/ (DeriveMXFP4). The connector,
// the DiT and the VAE are not ported.
package ming

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/palette"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/syncx"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// Source reads a checkpoint's files whole and in ranges (qwen35.Source: a directory, or Hugging
// Face over HTTP a layer at a time).
type Source = qwen35.Source

// Sub is src's files under dir (Ming's language model is in its repository's mllm/).
func Sub(src Source, dir string) Source { return subSource{src, dir} }

type subSource struct {
	src Source
	dir string
}

func (s subSource) ReadFile(name string) ([]byte, error) { return s.src.ReadFile(s.dir + "/" + name) }
func (s subSource) ReadRange(name string, off, n int64) ([]byte, error) {
	return s.src.ReadRange(s.dir+"/"+name, off, n)
}

// DeriveKey is the key DeriveMXFP4 adds to config.json: what it did, and from what.
const DeriveKey = "bonsaiai_mxfp4"

// legacyDeriveKey is DeriveKey as hwnpu (BonsaiAI's name before) wrote it: the checkpoints it
// derived are the same, and are not derived again.
const legacyDeriveKey = "hwnpu_mxfp4"

// IsDerived reports whether dir holds a whole checkpoint DeriveMXFP4 wrote (config.json comes
// last).
func IsDerived(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return false
	}
	var m map[string]json.RawMessage
	if json.Unmarshal(raw, &m) != nil {
		return false
	}
	var d struct {
		Version int `json:"version"`
	}
	v, ok := m[DeriveKey]
	if !ok {
		v = m[legacyDeriveKey]
	}
	return json.Unmarshal(v, &d) == nil && d.Version >= DeriveVersion
}

// DeriveVersion is what DeriveMXFP4 writes: 2 keeps the image router (image_gate).
const DeriveVersion = 2

// deriveFiles are the files besides the weights DeriveMXFP4 copies when the source has them.
var deriveFiles = []string{"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"}

// DeriveMXFP4 writes into out the checkpoint the text encoder runs from: the language model of
// Ming's mllm/ (src) with its routed experts in MXFP4, which the host runs as they are
// (internal/mxfp4, experts.MXFP4), and its other tensors as they are, renamed as Ling's own
// (mil.Prefix, model.model. to model.). Ming's experts are bf16, a tensor an expert and
// projection: 31 GB of the 34, which a 16 GB Mac cannot map; as MXFP4 they are 8.1 GB. A layer's
// gate and up projections become one tensor (experts, 2 inter, hidden/32, 16) with their rows
// interleaved (the gate the even rows) and its scales (experts, 2 inter, hidden/32), the down
// projection (experts, hidden, inter/32, 16) and (experts, hidden, inter/32), each row in blocks
// of 32 values with a power of two scale (mxfp4.Encode), as gpt-oss's and Qwen3.6's derived ones.
//
// Left out: the vision tower (vision.), its projection (linear_proj.), the audio router (a text
// row takes gate, the learned queries' rows image_gate), and the head (model.lm_head: the text encoder reads hidden
// states, and the vocabulary's 157184 rows are 0.6 GB).
//
// It writes a file a layer (model-layer-NN.safetensors) and one of the rest, each whole or not
// at all, and skips the files there already: a run cut off goes on where it stopped. The index,
// the tokenizer's files and config.json (Ming's llm_config with DeriveKey) come last.
func DeriveMXFP4(src Source, from, out string, log io.Writer) error {
	raw, err := src.ReadFile("config.json")
	if err != nil {
		return err
	}
	l, err := mil.ParseLing(raw)
	if err != nil {
		return err
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return err
	}
	if inner, ok := cfg["llm_config"].(map[string]any); ok {
		cfg = inner
	}
	idx, err := src.ReadFile("model.safetensors.index.json")
	if err != nil {
		return err
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(idx, &ix); err != nil {
		return fmt.Errorf("ming: model.safetensors.index.json: %w", err)
	}
	var files []string
	for _, f := range ix.WeightMap {
		if !slices.Contains(files, f) {
			files = append(files, f)
		}
	}
	sort.Strings(files)
	tensors := map[string]tensorAt{} // by the source's name
	for _, f := range files {
		h, err := readHeader(src, f)
		if err != nil {
			return err
		}
		for name, t := range h.tensors {
			tensors[name] = tensorAt{name: name, file: f, header: h, t: t}
		}
	}
	// the source's prefix of the text model: Ming's model.model., Ling's own model.
	from0 := "model.model."
	if _, ok := tensors[from0+"word_embeddings.weight"]; !ok {
		from0 = mil.Prefix
	}
	rename := func(name string) string { return mil.Prefix + strings.TrimPrefix(name, from0) }
	layerRe := regexp.MustCompile(`^` + regexp.QuoteMeta(from0) + `layers\.(\d+)\.(.*)$`)
	expertRe := regexp.MustCompile(`^mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$`)
	groups := map[string][]tensorAt{}
	experts := map[int]map[string]tensorAt{} // a layer's experts' tensors, by "E.proj"
	for name, t := range tensors {
		if !strings.HasPrefix(name, from0) || strings.HasPrefix(name, from0+"lm_head") || name == "model.lm_head.weight" {
			continue
		}
		g := "model-rest.safetensors"
		if m := layerRe.FindStringSubmatch(name); m != nil {
			var i int
			fmt.Sscan(m[1], &i)
			rest := m[2]
			if strings.HasPrefix(rest, "mlp.audio_gate.") {
				continue
			}
			if e := expertRe.FindStringSubmatch(rest); e != nil {
				if experts[i] == nil {
					experts[i] = map[string]tensorAt{}
				}
				experts[i][e[1]+"."+e[2]] = t
				continue
			}
			g = fmt.Sprintf("model-layer-%02d.safetensors", i)
		}
		groups[g] = append(groups[g], t)
	}
	for i := l.Dense; i < l.Layers; i++ {
		if len(experts[i]) != 3*l.Experts {
			return fmt.Errorf("ming: layer %d has %d of its experts' %d tensors", i, len(experts[i]), 3*l.Experts)
		}
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	var outNames []string
	for g := range groups {
		outNames = append(outNames, g)
	}
	sort.Strings(outNames)
	weightMap := map[string]string{}
	var total int64
	start := time.Now()
	for n, g := range outNames {
		path := filepath.Join(out, g)
		if f, err := safetensors.Open(path); err == nil {
			for _, name := range f.Names() {
				weightMap[name] = g
			}
			f.Close()
			if st, err := os.Stat(path); err == nil {
				total += st.Size()
			}
			fmt.Fprintf(log, "%s: there already (%d of %d)\n", g, n+1, len(outNames))
			continue
		}
		t0 := time.Now()
		ts := groups[g]
		sort.Slice(ts, func(a, b int) bool { return ts[a].name < ts[b].name })
		var outs []safetensors.Out
		add := func(name, dtype string, shape []int, b []byte) {
			outs = append(outs, safetensors.Out{Name: name, DType: dtype, Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
		}
		for _, t := range ts {
			b, err := t.read(src, 0, t.t.Offsets[1]-t.t.Offsets[0])
			if err != nil {
				return err
			}
			add(rename(t.name), t.t.DType, t.t.Shape, b)
		}
		var layer int
		if _, err := fmt.Sscanf(g, "model-layer-%02d.safetensors", &layer); err == nil && experts[layer] != nil {
			names := mil.ExpertsNames(layer)
			gw, ge, dw, de, err := encodeLayer(src, l, experts[layer])
			if err != nil {
				return fmt.Errorf("ming: layer %d's experts: %w", layer, err)
			}
			E, H, I := l.Experts, l.Hidden, l.Inter
			add(names.GateUpBlocks, "U8", []int{E, 2 * I, H / 32, 16}, gw)
			add(names.GateUpScales, "U8", []int{E, 2 * I, H / 32}, ge)
			add(names.DownBlocks, "U8", []int{E, H, I / 32, 16}, dw)
			add(names.DownScales, "U8", []int{E, H, I / 32}, de)
		}
		var size int64
		for _, o := range outs {
			weightMap[o.Name] = g
			size += o.Size
		}
		if err := safetensors.Write(path, outs, map[string]string{"format": "pt"}); err != nil {
			return err
		}
		total += size
		fmt.Fprintf(log, "%s: %d tensors, %.2f GB in %.0f s (%d of %d, %.1f min so far)\n", g, len(outs), float64(size)/1e9, time.Since(t0).Seconds(), n+1, len(outNames), time.Since(start).Minutes())
	}
	ib, err := json.MarshalIndent(map[string]any{"metadata": map[string]any{"total_size": total}, "weight_map": weightMap}, "", "  ")
	if err != nil {
		return err
	}
	if err := writeFile(filepath.Join(out, "model.safetensors.index.json"), ib); err != nil {
		return err
	}
	for _, f := range deriveFiles {
		b, err := src.ReadFile(f)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if err := writeFile(filepath.Join(out, f), b); err != nil {
			return err
		}
	}
	cfg[DeriveKey] = map[string]any{"version": DeriveVersion, "from": from, "experts": "mxfp4 (gate and up interleaved, the gate the even rows)",
		"renamed": from0 + " to " + mil.Prefix, "dropped": []string{"vision.", "linear_proj.", "lm_head", "audio_gate"}}
	cb, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	// config.json last: a directory with it is whole
	if err := writeFile(filepath.Join(out, "config.json"), cb); err != nil {
		return err
	}
	fmt.Fprintf(log, "%s: %.2f GB in %d files, %.1f min\n", out, float64(total)/1e9, len(outNames), time.Since(start).Minutes())
	return nil
}

// encodeLayer encodes a layer's experts (ts by "E.gate", "E.up", "E.down") in MXFP4, a few
// experts read at a time.
func encodeLayer(src Source, l Ling, ts map[string]tensorAt) (gw, ge, dw, de []byte, err error) {
	E, H, I := l.Experts, l.Hidden, l.Inter
	gw, ge = make([]byte, E*2*I*H/2), make([]byte, E*2*I*H/32)
	dw, de = make([]byte, E*H*I/2), make([]byte, E*H*I/32)
	err = syncx.ForEachIndexAll(context.Background(), 8, E, func(_ context.Context, e int) error {
		read := func(proj string, rows, cols int) ([]float32, error) {
			t, ok := ts[fmt.Sprintf("%d.%s", e, proj)]
			if !ok {
				return nil, fmt.Errorf("no expert %d's %s", e, proj)
			}
			if !slices.Equal(t.t.Shape, []int{rows, cols}) {
				return nil, fmt.Errorf("%s is %v, want [%d %d]", t.name, t.t.Shape, rows, cols)
			}
			b, err := t.read(src, 0, t.t.Offsets[1]-t.t.Offsets[0])
			if err != nil {
				return nil, err
			}
			v := make([]float32, rows*cols)
			if !decode(v, b, t.t.DType) {
				return nil, fmt.Errorf("%s: dtype %s", t.name, t.t.DType)
			}
			return v, nil
		}
		gate, err := read("gate", I, H)
		if err != nil {
			return err
		}
		up, err := read("up", I, H)
		if err != nil {
			return err
		}
		down, err := read("down", H, I)
		if err != nil {
			return err
		}
		for r := 0; r < 2*I; r++ {
			row := gate[(r/2)*H : (r/2+1)*H] // the gate the even rows
			if r%2 == 1 {
				row = up[(r/2)*H : (r/2+1)*H]
			}
			o := (e*2*I + r) * H
			mxfp4.Encode(gw[o/2:(o+H)/2], ge[o/32:(o+H)/32], row)
		}
		for r := 0; r < H; r++ {
			o := (e*H + r) * I
			mxfp4.Encode(dw[o/2:(o+I)/2], de[o/32:(o+I)/32], down[r*I:(r+1)*I])
		}
		return nil
	})
	return gw, ge, dw, de, err
}

// Ling is the language model's shape (mil.Ling).
type Ling = mil.Ling

func writeFile(path string, b []byte) error {
	if err := os.WriteFile(path+".tmp", b, 0o644); err != nil {
		return err
	}
	return os.Rename(path+".tmp", path)
}

type header struct {
	base    int64 // where the data begins
	tensors map[string]tensorInfo
}

type tensorInfo struct {
	DType   string  `json:"dtype"`
	Shape   []int   `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}

type tensorAt struct {
	name   string
	file   string
	header *header
	t      tensorInfo
}

func (t tensorAt) read(src Source, off, n int64) ([]byte, error) {
	return src.ReadRange(t.file, t.header.base+t.t.Offsets[0]+off, n)
}

func readHeader(src Source, file string) (*header, error) {
	b, err := src.ReadRange(file, 0, 8)
	if err != nil {
		return nil, err
	}
	n := int64(binary.LittleEndian.Uint64(b))
	if n <= 0 || n > 100<<20 {
		return nil, fmt.Errorf("ming: %s: a header of %d bytes", file, n)
	}
	hb, err := src.ReadRange(file, 8, n)
	if err != nil {
		return nil, err
	}
	var all map[string]json.RawMessage
	if err := json.Unmarshal(bytes.TrimRight(hb, " \x00"), &all); err != nil {
		return nil, fmt.Errorf("ming: %s's header: %w", file, err)
	}
	h := &header{base: 8 + n, tensors: map[string]tensorInfo{}}
	for name, v := range all {
		if name == "__metadata__" {
			continue
		}
		var t tensorInfo
		if err := json.Unmarshal(v, &t); err != nil || len(t.Offsets) != 2 {
			return nil, fmt.Errorf("ming: %s: tensor %s: %v", file, name, err)
		}
		h.tensors[name] = t
	}
	return h, nil
}

// decode reads len(dst) values of dtype from raw.
func decode(dst []float32, raw []byte, dtype string) bool {
	switch dtype {
	case "BF16":
		if len(raw) < 2*len(dst) {
			return false
		}
		for i := range dst {
			dst[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16)
		}
	case "F16":
		vecops.F16ToF32(dst, raw[:2*len(dst)])
	case "F32":
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
	default:
		return false
	}
	return true
}

// ExpertsLUT4 writes into out, a file a MoE layer (lut4-layer-NN.safetensors), Ming's routed
// experts (src, its mllm/) palettized as the Neural Engine reads constant weights: a 16 entry
// table a block of 16 rows (palette.Quantize, whole rows: the Neural Engine uses the first
// column block alone), with mode's fitting. Each expert's projections are E.gate, E.up, E.down
// (indices, packed low nibble first) and E.gate.lut, ... (fp16 tables, rows/16 x 16). For
// measuring what lut4 experts cost against MXFP4 (tools/ref/ref_ming_ling.py --lut4).
func ExpertsLUT4(src Source, out string, mode palette.Mode, log io.Writer) error {
	raw, err := src.ReadFile("config.json")
	if err != nil {
		return err
	}
	l, err := mil.ParseLing(raw)
	if err != nil {
		return err
	}
	idx, err := src.ReadFile("model.safetensors.index.json")
	if err != nil {
		return err
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(idx, &ix); err != nil {
		return err
	}
	headers := map[string]*header{}
	at := func(name string) (tensorAt, error) {
		f, ok := ix.WeightMap[name]
		if !ok {
			return tensorAt{}, fmt.Errorf("ming: no tensor %s", name)
		}
		h := headers[f]
		if h == nil {
			if h, err = readHeader(src, f); err != nil {
				return tensorAt{}, err
			}
			headers[f] = h
		}
		return tensorAt{name: name, file: f, header: h, t: h.tensors[name]}, nil
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	from0 := "model.model."
	if _, ok := ix.WeightMap[from0+"word_embeddings.weight"]; !ok {
		from0 = mil.Prefix
	}
	for layer := l.Dense; layer < l.Layers; layer++ {
		path := filepath.Join(out, fmt.Sprintf("lut4-layer-%02d.safetensors", layer))
		if _, err := os.Stat(path); err == nil {
			continue
		}
		t0 := time.Now()
		outs := make([][]safetensors.Out, l.Experts)
		err := syncx.ForEachIndexAll(context.Background(), 4, l.Experts, func(_ context.Context, e int) error {
			for _, p := range []struct {
				name       string
				rows, cols int
			}{{"gate", l.Inter, l.Hidden}, {"up", l.Inter, l.Hidden}, {"down", l.Hidden, l.Inter}} {
				t, err := at(fmt.Sprintf("%slayers.%d.mlp.experts.%d.%s_proj.weight", from0, layer, e, p.name))
				if err != nil {
					return err
				}
				b, err := t.read(src, 0, t.t.Offsets[1]-t.t.Offsets[0])
				if err != nil {
					return err
				}
				v := make([]float32, p.rows*p.cols)
				if !decode(v, b, t.t.DType) {
					return fmt.Errorf("%s: dtype %s", t.name, t.t.DType)
				}
				q := palette.Quantize(v, p.rows, p.cols, 16, 0, 8, mode)
				lut := make([]byte, 2*len(q.LUT))
				for i, x := range q.LUT {
					binary.LittleEndian.PutUint16(lut[2*i:], x)
				}
				n := fmt.Sprintf("%d.%s", e, p.name)
				outs[e] = append(outs[e],
					safetensors.Out{Name: n, DType: "U8", Shape: []int{len(q.Indices)}, Size: int64(len(q.Indices)), Data: bytes.NewReader(q.Indices)},
					safetensors.Out{Name: n + ".lut", DType: "F16", Shape: []int{p.rows / 16, 16}, Size: int64(len(lut)), Data: bytes.NewReader(lut)})
			}
			return nil
		})
		if err != nil {
			return err
		}
		var all []safetensors.Out
		for _, o := range outs {
			all = append(all, o...)
		}
		if err := safetensors.Write(path, all, nil); err != nil {
			return err
		}
		fmt.Fprintf(log, "%s in %.0f s\n", filepath.Base(path), time.Since(t0).Seconds())
	}
	return nil
}

// LayerExperts reads layer's routed experts from Ming's mllm/ (src) as float32: every expert's
// gate rows then its up rows (experts x 2 inter, hidden), and every expert's down projection
// (experts x hidden, inter), mil.ExpertsPart's inputs.
func LayerExperts(src Source, layer int) (gateUp, down []float32, err error) {
	raw, err := src.ReadFile("config.json")
	if err != nil {
		return nil, nil, err
	}
	l, err := mil.ParseLing(raw)
	if err != nil {
		return nil, nil, err
	}
	idx, err := src.ReadFile("model.safetensors.index.json")
	if err != nil {
		return nil, nil, err
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(idx, &ix); err != nil {
		return nil, nil, err
	}
	headers := map[string]*header{}
	var mu sync.Mutex
	read := func(name string, dst []float32) error {
		f, ok := ix.WeightMap[name]
		if !ok {
			return fmt.Errorf("ming: no tensor %s", name)
		}
		mu.Lock()
		h := headers[f]
		if h == nil {
			var err error
			if h, err = readHeader(src, f); err != nil {
				mu.Unlock()
				return err
			}
			headers[f] = h
		}
		mu.Unlock()
		t := tensorAt{name: name, file: f, header: h, t: h.tensors[name]}
		b, err := t.read(src, 0, t.t.Offsets[1]-t.t.Offsets[0])
		if err != nil {
			return err
		}
		if !decode(dst, b, t.t.DType) {
			return fmt.Errorf("%s: dtype %s", name, t.t.DType)
		}
		return nil
	}
	E, H, I := l.Experts, l.Hidden, l.Inter
	gateUp, down = make([]float32, E*2*I*H), make([]float32, E*H*I)
	p := fmt.Sprintf("model.model.layers.%d.mlp.experts.", layer)
	err = syncx.ForEachIndexAll(context.Background(), 8, E, func(_ context.Context, e int) error {
		if err := read(fmt.Sprintf("%s%d.gate_proj.weight", p, e), gateUp[e*2*I*H:(e*2*I+I)*H]); err != nil {
			return err
		}
		if err := read(fmt.Sprintf("%s%d.up_proj.weight", p, e), gateUp[(e*2*I+I)*H:(e+1)*2*I*H]); err != nil {
			return err
		}
		return read(fmt.Sprintf("%s%d.down_proj.weight", p, e), down[e*H*I:(e+1)*H*I])
	})
	return gateUp, down, err
}
