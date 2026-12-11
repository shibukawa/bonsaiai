package gptoss

import (
	"bytes"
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
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// A model made from gpt-oss by rewriting its weights (a fine-tune, one with its refusals taken
// out) is saved by Transformers with the experts unpacked: gate_up_proj and down_proj in bf16,
// 41.8 GB where the release is 13.8, and no quantization_config. bonsaiai runs gpt-oss's experts
// from MXFP4 as the release holds them (Config.HostExperts, tools/amd/iron_gptoss.py), so such a
// checkpoint is packed again first: DeriveMXFP4.

// Unpacked is the model of a checkpoint whose experts are unpacked (ExpertsUnpacked): Config,
// with the experts' tensors as that checkpoint holds them, to be packed again before it is
// converted (llm.Repacked). The structure's LoadConfig gives it for such a config.json.
type Unpacked struct{ *Config }

var (
	_ llm.HostTensored = Unpacked{}
	_ llm.Repacked     = Unpacked{}
)

func init() {
	load := Arch.LoadConfig
	Arch.LoadConfig = func(raw []byte) (llm.Model, error) {
		m, err := load(raw)
		if c, ok := m.(*Config); ok && err == nil && ExpertsUnpacked(raw) {
			return Unpacked{c}, nil
		}
		return m, err
	}
}

// HostTensors are the experts' tensors unpacked, which Transformers writes transposed
// (llm.HostTensored).
func (c Unpacked) HostTensors() map[string][]int {
	E, H, I := c.NumExperts, c.HiddenSize, c.IntermediateSize
	t := map[string][]int{}
	for l := range c.NumLayers {
		p := fmt.Sprintf("model.layers.%d.mlp.experts.", l)
		t[p+"gate_up_proj"], t[p+"gate_up_proj_bias"] = []int{E, H, 2 * I}, []int{E, 2 * I}
		t[p+"down_proj"], t[p+"down_proj_bias"] = []int{E, I, H}, []int{E, H}
	}
	return t
}

// Unpacked says that the experts are bf16 (llm.Repacked).
func (c Unpacked) Unpacked() string {
	return "the experts are bf16, not the release's MXFP4: packed again in MXFP4 before converting (4 bits a weight, so rewritten weights are rounded)"
}

// Repack writes dir's checkpoint with its experts in MXFP4 into out (DeriveMXFP4), unless out
// has it whole (llm.Repacked).
func (c Unpacked) Repack(dir, out string, log io.Writer) error {
	if raw, err := os.ReadFile(filepath.Join(out, "config.json")); err == nil && IsDerived(raw) {
		return nil
	}
	fmt.Fprintf(log, "%s: its experts are bf16; writing a checkpoint with them in MXFP4 into %s\n", dir, out)
	return DeriveMXFP4(qwen35.DirSource(dir), dir, out, log)
}

// DeriveKey is the key DeriveMXFP4 adds to config.json: what it did, and from what.
const DeriveKey = qwen35.DeriveKey

// deriveFiles are copied beside the weights when the source has them.
var deriveFiles = []string{"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "special_tokens_map.json", "LICENSE"}

var expertsLayer = regexp.MustCompile(`^model\.layers\.(\d+)\.`)

// ExpertsUnpacked reports whether config.json (raw) is of a gpt-oss checkpoint whose experts
// are not MXFP4: one without quantization_config, as Transformers writes a model it loaded
// unpacked, and not one DeriveMXFP4 wrote.
func ExpertsUnpacked(raw []byte) bool {
	var c struct {
		ModelType string           `json:"model_type"`
		Quant     *json.RawMessage `json:"quantization_config"`
	}
	return json.Unmarshal(raw, &c) == nil && c.ModelType == "gpt_oss" && c.Quant == nil
}

// DeriveMXFP4 writes into out the checkpoint of src with its experts packed in MXFP4 as
// gpt-oss's release holds them: a layer's gate_up_proj (experts, hidden, 2 x intermediate) and
// down_proj (experts, intermediate, hidden), which Transformers unpacks transposed, become
// gate_up_proj_blocks and _scales (experts, 2 x intermediate, hidden / 32, 16) and down_proj's
// (experts, hidden, intermediate / 32, 16); every other tensor is copied. A value the release
// held comes back as it was (a block of e2m1 values has a scale that writes them exactly);
// rewritten weights are rounded to 4 bits (mxfp4.Encode), so the experts are no longer those of
// the checkpoint read.
//
// It writes a file a layer and one of the rest, each whole or not at all, and skips the files
// there already: a run cut off goes on. The index, the tokenizer's files and config.json (with
// quantization_config and DeriveKey, last) come after.
func DeriveMXFP4(src qwen35.Source, from, out string, log io.Writer) error {
	raw, err := src.ReadFile("config.json")
	if err != nil {
		return err
	}
	if !ExpertsUnpacked(raw) {
		return errors.New("gptoss: the checkpoint's experts are MXFP4 already (config.json has quantization_config)")
	}
	loaded, err := ParseConfig(raw)
	if err != nil {
		return err
	}
	c := loaded
	weightMapIn, err := sourceIndex(src)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	headers := map[string]*stHeader{}
	groups := map[string][]tensorAt{}
	for _, name := range slices.Sorted(mapKeys(weightMapIn)) {
		file := weightMapIn[name]
		h := headers[file]
		if h == nil {
			if h, err = readHeader(src, file); err != nil {
				return err
			}
			headers[file] = h
		}
		t, ok := h.tensors[name]
		if !ok {
			return fmt.Errorf("gptoss: %s is not in %s", name, file)
		}
		g := "model-rest.safetensors"
		if m := expertsLayer.FindStringSubmatch(name); m != nil {
			l, _ := strconv.Atoi(m[1])
			g = fmt.Sprintf("model-layer-%02d.safetensors", l)
		}
		groups[g] = append(groups[g], tensorAt{name: name, file: file, base: h.base, t: t})
	}
	outNames := slices.Sorted(mapKeys(groups))
	weightMap := map[string]string{}
	var total int64
	packed := 0
	start := time.Now()
	for i, g := range outNames {
		path := filepath.Join(out, g)
		if f, err := safetensors.Open(path); err == nil {
			for _, n := range f.Names() {
				weightMap[n] = g
				if strings.HasSuffix(n, "_blocks") {
					packed++
				}
			}
			f.Close()
			if st, err := os.Stat(path); err == nil {
				total += st.Size()
			}
			fmt.Fprintf(log, "%s: there already (%d of %d)\n", g, i+1, len(outNames))
			continue
		}
		t0 := time.Now()
		outs, n, err := c.deriveGroup(src, groups[g])
		if err != nil {
			return fmt.Errorf("gptoss: %s: %w", g, err)
		}
		packed += n
		var size int64
		for _, o := range outs {
			weightMap[o.Name] = g
			size += o.Size
		}
		if err := safetensors.Write(path, outs, map[string]string{"format": "pt"}); err != nil {
			return err
		}
		total += size
		fmt.Fprintf(log, "%s: %d tensors, %.2f GB in %.0f s (%d of %d, %.0f min so far)\n", g, len(outs), float64(size)/1e9, time.Since(t0).Seconds(), i+1, len(outNames), time.Since(start).Minutes())
	}
	if want := 2 * c.NumLayers; packed != want {
		return fmt.Errorf("gptoss: %d experts tensors packed, want %d (gate_up_proj and down_proj of %d layers)", packed, want, c.NumLayers)
	}
	ib, err := json.MarshalIndent(map[string]any{"metadata": map[string]any{"total_size": total}, "weight_map": weightMap}, "", "  ")
	if err != nil {
		return err
	}
	if err := writeFile(filepath.Join(out, "model.safetensors.index.json"), ib); err != nil {
		return err
	}
	for _, name := range deriveFiles {
		b, err := src.ReadFile(name)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if err := writeFile(filepath.Join(out, name), b); err != nil {
			return err
		}
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return err
	}
	// as the release's config.json says it
	cfg["quantization_config"] = map[string]any{
		"quant_method":           "mxfp4",
		"modules_to_not_convert": []string{"model.layers.*.self_attn", "model.layers.*.mlp.router", "model.embed_tokens", "lm_head"},
	}
	cfg[DeriveKey] = map[string]any{"from": from, "experts": "mxfp4, packed again from the checkpoint's bf16 (bonsaiai-dev mxfp4)"}
	cb, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	// config.json last: a directory with it is whole
	if err := writeFile(filepath.Join(out, "config.json"), cb); err != nil {
		return err
	}
	fmt.Fprintf(log, "%s: %.2f GB in %d files, %.0f min\n", out, float64(total)/1e9, len(outNames), time.Since(start).Minutes())
	return nil
}

// IsDerived reports whether config.json (raw) is of a checkpoint DeriveMXFP4 wrote.
func IsDerived(raw []byte) bool { return qwen35.IsDerived(raw) }

// sourceIndex is the tensors' files: model.safetensors.index.json's weight_map, or every tensor
// of model.safetensors.
func sourceIndex(src qwen35.Source) (map[string]string, error) {
	idx, err := src.ReadFile("model.safetensors.index.json")
	if errors.Is(err, fs.ErrNotExist) {
		h, err := readHeader(src, "model.safetensors")
		if err != nil {
			return nil, err
		}
		m := map[string]string{}
		for n := range h.tensors {
			m[n] = "model.safetensors"
		}
		return m, nil
	}
	if err != nil {
		return nil, err
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(idx, &ix); err != nil {
		return nil, fmt.Errorf("gptoss: model.safetensors.index.json: %w", err)
	}
	return ix.WeightMap, nil
}

// deriveGroup is the tensors of one output file: the experts packed, the others as they are.
// packed is how many experts tensors it packed.
func (c *Config) deriveGroup(src qwen35.Source, ts []tensorAt) (outs []safetensors.Out, packed int, err error) {
	slices.SortFunc(ts, func(a, b tensorAt) int { return strings.Compare(a.name, b.name) })
	add := func(name, dtype string, shape []int, b []byte) {
		outs = append(outs, safetensors.Out{Name: name, DType: dtype, Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
	}
	E, H, I := c.NumExperts, c.HiddenSize, c.IntermediateSize
	for _, t := range ts {
		rows, cols := 0, 0
		switch {
		case strings.HasSuffix(t.name, ".mlp.experts.gate_up_proj"):
			rows, cols = 2*I, H
		case strings.HasSuffix(t.name, ".mlp.experts.down_proj"):
			rows, cols = H, I
		default:
			b, err := t.read(src, 0, t.t.Offsets[1]-t.t.Offsets[0])
			if err != nil {
				return nil, 0, err
			}
			add(t.name, t.t.DType, t.t.Shape, b)
			continue
		}
		// unpacked they are (experts, cols, rows): Transformers transposes what it unpacks
		if !slices.Equal(t.t.Shape, []int{E, cols, rows}) {
			return nil, 0, fmt.Errorf("%s is %v, want [%d %d %d]", t.name, t.t.Shape, E, cols, rows)
		}
		w, e, err := encodeExperts(src, t, E, rows, cols)
		if err != nil {
			return nil, 0, err
		}
		add(t.name+"_blocks", "U8", []int{E, rows, cols / mxfp4.Block, 16}, w)
		add(t.name+"_scales", "U8", []int{E, rows, cols / mxfp4.Block}, e)
		packed++
	}
	return outs, packed, nil
}

// encodeExperts reads an experts tensor stored (experts, cols, rows), an expert at a time over
// the CPU's cores, and writes each of its rows (rows of cols values) in MXFP4.
func encodeExperts(src qwen35.Source, t tensorAt, E, rows, cols int) (w, e []byte, err error) {
	es := dtypeSize(t.t.DType)
	if es == 0 {
		return nil, nil, fmt.Errorf("%s: dtype %s", t.name, t.t.DType)
	}
	per := int64(rows) * int64(cols) * int64(es)
	w, e = make([]byte, E*rows*cols/2), make([]byte, E*rows*cols/mxfp4.Block)
	var wg sync.WaitGroup
	sem := make(chan struct{}, min(runtime.NumCPU(), 8))
	errs := make([]error, E)
	for k := range E {
		sem <- struct{}{}
		wg.Add(1)
		go func(k int) {
			defer func() { <-sem; wg.Done() }()
			b, err := t.read(src, int64(k)*per, per)
			if err != nil {
				errs[k] = err
				return
			}
			EncodeTransposed(w[k*rows*cols/2:], e[k*rows*cols/mxfp4.Block:], b, t.t.DType, rows, cols)
		}(k)
	}
	wg.Wait()
	return w, e, errors.Join(errs...)
}

// EncodeTransposed writes in MXFP4 the rows by cols matrix whose values raw holds transposed
// (cols by rows, of dtype BF16, F16 or F32): row r is the values at r of each of the cols.
func EncodeTransposed(w, e, raw []byte, dtype string, rows, cols int) {
	es := dtypeSize(dtype)
	row := make([]float32, cols)
	for r := range rows {
		for j := range cols {
			row[j] = value(raw[(j*rows+r)*es:], dtype)
		}
		o := r * cols
		mxfp4.Encode(w[o/2:(o+cols)/2], e[o/mxfp4.Block:(o+cols)/mxfp4.Block], row)
	}
}

func dtypeSize(dt string) int {
	switch dt {
	case "BF16", "F16":
		return 2
	case "F32":
		return 4
	}
	return 0
}

func value(raw []byte, dtype string) float32 {
	switch dtype {
	case "BF16":
		return math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw)) << 16)
	case "F16":
		return f16(binary.LittleEndian.Uint16(raw))
	}
	return math.Float32frombits(binary.LittleEndian.Uint32(raw))
}

// f16 is a half as a float32.
func f16(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp, frac := uint32(h>>10)&0x1f, uint32(h)&0x3ff
	switch exp {
	case 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		for frac&0x400 == 0 { // subnormal: normalize
			frac <<= 1
			exp--
		}
		exp++
		frac &= 0x3ff
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | frac<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | frac<<13)
}

type stTensor struct {
	DType   string  `json:"dtype"`
	Shape   []int   `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}

type stHeader struct {
	base    int64
	tensors map[string]stTensor
}

type tensorAt struct {
	name, file string
	base       int64
	t          stTensor
}

func (t tensorAt) read(src qwen35.Source, off, n int64) ([]byte, error) {
	return src.ReadRange(t.file, t.base+t.t.Offsets[0]+off, n)
}

func readHeader(src qwen35.Source, file string) (*stHeader, error) {
	b, err := src.ReadRange(file, 0, 8)
	if err != nil {
		return nil, err
	}
	n := int64(binary.LittleEndian.Uint64(b))
	if n <= 0 || n > 100<<20 {
		return nil, fmt.Errorf("gptoss: %s: a header of %d bytes", file, n)
	}
	hb, err := src.ReadRange(file, 8, n)
	if err != nil {
		return nil, err
	}
	var all map[string]json.RawMessage
	if err := json.Unmarshal(bytes.TrimRight(hb, " \x00"), &all); err != nil {
		return nil, fmt.Errorf("gptoss: %s's header: %w", file, err)
	}
	h := &stHeader{base: 8 + n, tensors: map[string]stTensor{}}
	for name, v := range all {
		if name == "__metadata__" {
			continue
		}
		var t stTensor
		if err := json.Unmarshal(v, &t); err != nil || len(t.Offsets) != 2 {
			return nil, fmt.Errorf("gptoss: %s: tensor %s: %v", file, name, err)
		}
		h.tensors[name] = t
	}
	return h, nil
}

func writeFile(path string, b []byte) error {
	if err := os.WriteFile(path+".tmp", b, 0o644); err != nil {
		return err
	}
	return os.Rename(path+".tmp", path)
}

func mapKeys[V any](m map[string]V) func(yield func(string) bool) {
	return func(yield func(string) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}
