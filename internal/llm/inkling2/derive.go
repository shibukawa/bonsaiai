package inkling2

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
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// DeriveKey is the key Derive adds to config.json: what it did, and the layers whose experts it
// made Q8.
const DeriveKey = "bonsaiai_host_experts"

type derived struct {
	From     string `json:"from"`
	Q8Layers []int  `json:"q8_layers"`
	// Form is how the release's MXFP8 experts were written: FormQ8 ("" before it was told),
	// FormNVFP4
	Form string `json:"form,omitempty"`
}

// The forms a derived checkpoint has the release's MXFP8 experts in (DeriveHostExpertsForm): Q8,
// 8 bits as released (0.54 % off), or NVFP4 as the release's other experts, 4 bits (8.6 % off; a
// 16 GB Mac reads 2 GB less of them: Inkling-2-Mini's KL 0.0314 against 0.0145).
const (
	FormQ8    = "q8"
	FormNVFP4 = "nvfp4"
)

// deriveFiles are the files besides config.json and the weights that Derive copies when the source
// has them: what bonsaiai reads to tokenize and chat.
var deriveFiles = []string{"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "special_tokens_map.json", "LICENSE"}

// The names of a decoder layer's experts in the checkpoint Derive writes (experts.MXFP4), the same
// for both forms, told apart by the values' type (experts.FormatNVFP4OrQ8): NVFP4's U8 with the
// factors, Q8's I8. A record of them does not depend on which layers of the release are MXFP8.
const (
	gateUpValues, gateUpScales, gateUpFactor = "w13_values", "w13_scales", "w13_factor"
	downValues, downScales, downFactor       = "w2_values", "w2_scales", "w2_factor"
)

// HostExperts are layer v's experts in the checkpoint Derive writes: NVFP4 (the release's values,
// FP8 scales and each expert's factor) or Q8 (the release's MXFP8 ones), the host telling which by
// their type, the gate and up rows interleaved as the release has them; and the router with its
// bias, added to the sigmoid of the logits to choose them, and the norm before it. It is the same
// whichever config.json the model was read from (the release's, which does not say).
func (c *Config) HostExperts(v int) experts.MXFP4 {
	l := c.WeightLayer(v)
	p := layerPrefix(l) + "mlp.experts."
	// the router, its bias and the norm before it, from which the host guesses the next layer's
	// experts: the experts' input over this layer's norm weight, times the next one's; the bias
	// is also the choice's (added to choose the experts, not to weigh them)
	return experts.MXFP4{Format: experts.FormatNVFP4OrQ8,
		GateUpBlocks: p + gateUpValues, GateUpScales: p + gateUpScales, GateUpFactor: p + gateUpFactor,
		DownBlocks: p + downValues, DownScales: p + downScales, DownFactor: p + downFactor,
		Router: layerPrefix(l) + "mlp.gate.weight", RouterBias: layerPrefix(l) + "mlp.gate.bias",
		ChoiceBias: layerPrefix(l) + "mlp.gate.bias",
		Norm:       layerPrefix(l) + "mlp_norm.weight", RouterSigmoid: true}
}

// ExpertAct is Inkling2LoopSoftcappedSwiGLU.
func (c *Config) ExpertAct() experts.Act {
	return experts.Act{Kind: experts.ActSoftcap, GateCap: c.GateSoftcap, UpCap: c.UpSoftcap}
}

// Derive writes the checkpoint with the experts as the host runs them (DeriveHostExperts) of the
// Hugging Face repository repo (OWNER/NAME, or OWNER/NAME@REVISION) into dir (llm.HostDerived),
// read over HTTP a layer at a time; a dir with its config.json is whole, and left as it is.
func (c *Config) Derive(ctx context.Context, repo, dir string, log io.Writer) error {
	return c.DeriveForm(ctx, repo, dir, FormQ8, log)
}

var _ llm.FormDerived = (*Config)(nil)

// DefaultExpertsForm is the form Derive writes the release's MXFP8 experts in (llm.FormDerived).
func (c *Config) DefaultExpertsForm() string { return FormQ8 }

// DeriveForm is Derive with the release's MXFP8 experts in form (llm.FormDerived: FormQ8, or
// FormNVFP4 where the experts must take less memory).
func (c *Config) DeriveForm(ctx context.Context, repo, dir, form string, log io.Writer) error {
	if form == "" {
		form = FormQ8
	}
	if raw, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil && IsDerived(raw) {
		return nil
	}
	fmt.Fprintf(log, "%s: writing a checkpoint with its experts as the host runs them (the release's 8 bit ones %s) into %s, read from Hugging Face a layer at a time (20 GB)\n", repo, form, dir)
	base, rev, _ := strings.Cut(repo, "@")
	src := qwen35.NewHTTPSource(ctx, base)
	src.Revision = rev
	return DeriveHostExpertsForm(src, "hf:"+repo, dir, form, log)
}

// IsDerived reports whether config.json (raw) is of a checkpoint DeriveHostExperts wrote.
func IsDerived(raw []byte) bool {
	var m map[string]json.RawMessage
	if json.Unmarshal(raw, &m) != nil {
		return false
	}
	_, ok := m[DeriveKey]
	return ok
}

// DeriveHostExperts writes into out a checkpoint of Inkling 2 whose experts are in the forms the
// host runs (experts.Host): the release's NVFP4 experts (ModelOpt's: values, FP8 scales a 16, and
// each expert's amax over the tensor's outer_scale_denominator) are copied with the factor
// worked out, its MXFP8 ones (FP8 values with a power of two a 32) are made Q8 (int8 a 32 with
// an fp16 scale: 0.5 % from the MXFP8 values on Inkling-2-Mini's layer 21, where MXFP4 would be
// 12 %). Every other tensor of the text model is copied as it is; the vision tower (model.visual.)
// is left out.
//
// It writes a file a layer and one of the rest, each whole or not at all, and skips the files
// there already, as qwen35.DeriveMXFP4; the index, config.json (with DeriveKey) and the tokenizer's
// files come last.
func DeriveHostExperts(src qwen35.Source, from, out string, log io.Writer) error {
	return DeriveHostExpertsForm(src, from, out, FormQ8, log)
}

// DeriveHostExpertsForm is DeriveHostExperts with the release's MXFP8 experts in form (FormQ8 or
// FormNVFP4: values from the MXFP8, each 16's FP8 scale searched, each expert's factor).
func DeriveHostExpertsForm(src qwen35.Source, from, out, form string, log io.Writer) error {
	if form != FormQ8 && form != FormNVFP4 {
		return fmt.Errorf("inkling2: the experts' form %q is not %s or %s", form, FormQ8, FormNVFP4)
	}
	raw, err := src.ReadFile("config.json")
	if err != nil {
		return err
	}
	c, err := ParseConfig(raw)
	if err != nil {
		return err
	}
	var files []string
	if idx, err := src.ReadFile("model.safetensors.index.json"); err == nil {
		var ix struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(idx, &ix); err != nil {
			return fmt.Errorf("inkling2: model.safetensors.index.json: %w", err)
		}
		for _, f := range ix.WeightMap {
			if !slices.Contains(files, f) {
				files = append(files, f)
			}
		}
		sort.Strings(files)
	} else if errors.Is(err, fs.ErrNotExist) {
		files = []string{"model.safetensors"}
	} else {
		return err
	}
	all := map[string]remote{}
	for _, f := range files {
		ts, err := readHeader(src, f)
		if err != nil {
			return err
		}
		for n, t := range ts {
			all[n] = t
		}
	}
	layerRe := regexp.MustCompile(`^` + regexp.QuoteMeta(prefix) + `layers\.(\d+)\.`)
	groups := map[string][]string{}
	q8 := map[int]bool{}
	for name, t := range all {
		if !strings.HasPrefix(name, prefix) {
			continue // the vision tower
		}
		g := "model-rest.safetensors"
		if m := layerRe.FindStringSubmatch(name); m != nil {
			var l int
			fmt.Sscan(m[1], &l)
			g = fmt.Sprintf("model-layer-%02d.safetensors", l)
			if strings.HasSuffix(name, ".mlp.experts.w13_weight") && t.DType == "F8_E4M3" {
				q8[l] = true
			}
		}
		groups[g] = append(groups[g], name)
	}
	if len(groups) == 0 {
		return fmt.Errorf("inkling2: no tensors of the text model under %s", prefix)
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	weightMap := map[string]string{}
	var total int64
	start := time.Now()
	outNames := slices.Sorted(func(yield func(string) bool) {
		for g := range groups {
			if !yield(g) {
				return
			}
		}
	})
	for i, g := range outNames {
		path := filepath.Join(out, g)
		if f, err := safetensors.Open(path); err == nil {
			for _, n := range f.Names() {
				weightMap[n] = g
			}
			f.Close()
			if st, err := os.Stat(path); err == nil {
				total += st.Size()
			}
			fmt.Fprintf(log, "%s: there already (%d of %d)\n", g, i+1, len(outNames))
			continue
		}
		t0 := time.Now()
		names := groups[g]
		sort.Strings(names)
		outs, err := c.deriveGroup(src, all, names, form)
		if err != nil {
			return fmt.Errorf("inkling2: %s: %w", g, err)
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
		fmt.Fprintf(log, "%s: %d tensors, %.2f GB in %.0f s (%d of %d, %.0f min so far)\n", g, len(outs), float64(size)/1e9, time.Since(t0).Seconds(), i+1, len(outNames), time.Since(start).Minutes())
	}
	idx, err := json.MarshalIndent(map[string]any{"metadata": map[string]any{"total_size": total}, "weight_map": weightMap}, "", "  ")
	if err != nil {
		return err
	}
	if err := writeFile(filepath.Join(out, "model.safetensors.index.json"), idx); err != nil {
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
	// the release's values as they are written (transformers' configs take 8.0 as a float, not 8)
	var cfg map[string]json.RawMessage
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return err
	}
	if form == FormNVFP4 {
		clear(q8) // the release's MXFP8 layers are NVFP4 here
	}
	mark, err := json.Marshal(derived{From: from, Form: form, Q8Layers: slices.Sorted(func(yield func(int) bool) {
		for l := range q8 {
			if !yield(l) {
				return
			}
		}
	})})
	if err != nil {
		return err
	}
	cfg[DeriveKey] = mark
	delete(cfg, "quantization_config") // the experts are no longer ModelOpt's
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

// deriveGroup is the tensors of one output file: the experts in the host's forms, the others as
// they are.
func (c *Config) deriveGroup(src qwen35.Source, all map[string]remote, names []string, form string) ([]safetensors.Out, error) {
	var outs []safetensors.Out
	add := func(name, dtype string, shape []int, b []byte) {
		outs = append(outs, safetensors.Out{Name: name, DType: dtype, Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
	}
	E, H, I := c.NumExperts, c.HiddenSize, c.Intermediate
	for _, name := range names {
		t := all[name]
		p, kind, isExpert := strings.Cut(name, ".mlp.experts.")
		if !isExpert {
			b, err := t.read(src, 0, t.size())
			if err != nil {
				return nil, err
			}
			add(name, t.DType, t.Shape, b)
			continue
		}
		p += ".mlp.experts."
		var rows, cols int
		var w, s, f string
		switch kind {
		case "w13_weight":
			rows, cols = 2*I, H
		case "w2_weight":
			rows, cols = H, I
		default:
			continue // the scales and factors, read with their values
		}
		scale := all[name+"_scale"]
		if t.DType == "F8_E4M3" {
			// MXFP8: (experts, rows, cols) values, (experts, rows, cols/32) exponents
			if !slices.Equal(t.Shape, []int{E, rows, cols}) || !slices.Equal(scale.Shape, []int{E, rows, cols / 32}) {
				return nil, fmt.Errorf("%s is %v with scales %v, want MXFP8 of [%d %d %d]", name, t.Shape, scale.Shape, E, rows, cols)
			}
			w, s, f = gateUpValues, gateUpScales, gateUpFactor
			if kind == "w2_weight" {
				w, s, f = downValues, downScales, downFactor
			}
			if form == FormNVFP4 {
				nw, ns, nf, err := nvExperts(src, t, scale, E, rows, cols)
				if err != nil {
					return nil, err
				}
				add(p+w, "U8", []int{E, rows, cols / 2}, nw)
				add(p+s, "U8", []int{E, rows, cols / 16}, ns)
				add(p+f, "F32", []int{E}, nf)
				continue
			}
			qw, qs, err := q8Experts(src, t, scale, E, rows, cols)
			if err != nil {
				return nil, err
			}
			add(p+w, "I8", []int{E, rows, cols}, qw)
			add(p+s, "U8", []int{E, rows, cols / 16}, qs)
			continue
		}
		// NVFP4: (experts, rows, cols/2) values, (experts, rows, cols/16) FP8 scales, (experts)
		// amax and the tensor's (1) outer_scale_denominator
		amax, den := all[name+"_amax"], all[name+"_outer_scale_denominator"]
		if t.DType != "U8" || !slices.Equal(t.Shape, []int{E, rows, cols / 2}) || !slices.Equal(scale.Shape, []int{E, rows, cols / 16}) ||
			!slices.Equal(amax.Shape, []int{E}) || den.Shape == nil {
			return nil, fmt.Errorf("%s is %s %v with scales %v, want NVFP4 of [%d %d %d]", name, t.DType, t.Shape, scale.Shape, E, rows, cols)
		}
		vb, err := t.read(src, 0, t.size())
		if err != nil {
			return nil, err
		}
		sb, err := scale.read(src, 0, scale.size())
		if err != nil {
			return nil, err
		}
		ab, err := amax.read(src, 0, amax.size())
		if err != nil {
			return nil, err
		}
		db, err := den.read(src, 0, den.size())
		if err != nil {
			return nil, err
		}
		d := math.Float32frombits(binary.LittleEndian.Uint32(db))
		fb := make([]byte, 4*E)
		for e := range E {
			a := math.Float32frombits(binary.LittleEndian.Uint32(ab[4*e:]))
			binary.LittleEndian.PutUint32(fb[4*e:], math.Float32bits(a/d))
		}
		w, s, f = gateUpValues, gateUpScales, gateUpFactor
		if kind == "w2_weight" {
			w, s, f = downValues, downScales, downFactor
		}
		add(p+w, "U8", []int{E, rows, cols / 2}, vb)
		add(p+s, "U8", []int{E, rows, cols / 16}, sb)
		add(p+f, "F32", []int{E}, fb)
	}
	return outs, nil
}

// nvExperts reads MXFP8 experts in pieces of a few experts and makes each NVFP4: an expert's
// factor from its largest magnitude (mxfp4.NVFactor), each row's values and FP8 scales by
// mxfp4.QuantizeNV; the factors F32.
func nvExperts(src qwen35.Source, t, scale remote, E, rows, cols int) (w, s, f []byte, err error) {
	w, s, f = make([]byte, E*rows*cols/2), make([]byte, E*rows*cols/16), make([]byte, 4*E)
	const piece = 8
	for first := 0; first < E; first += piece {
		n := min(piece, E-first)
		vb, err := t.read(src, int64(first*rows*cols), int64(n*rows*cols))
		if err != nil {
			return nil, nil, nil, err
		}
		sb, err := scale.read(src, int64(first*rows*cols/32), int64(n*rows*cols/32))
		if err != nil {
			return nil, nil, nil, err
		}
		var wg sync.WaitGroup
		for k := range n {
			wg.Add(1)
			go func(k int) {
				defer wg.Done()
				x := make([]float32, rows*cols)
				var amax float32
				for j := range x {
					o := k*rows*cols + j
					x[j] = mxfp4.FP8(vb[o]) * float32(math.Ldexp(1, int(sb[o/32])-127))
					amax = max(amax, float32(math.Abs(float64(x[j]))))
				}
				e := first + k
				g := mxfp4.NVFactor(amax)
				binary.LittleEndian.PutUint32(f[4*e:], math.Float32bits(g))
				for r := range rows {
					o := e*rows + r
					mxfp4.QuantizeNV(w[o*cols/2:(o+1)*cols/2], s[o*cols/16:(o+1)*cols/16], x[r*cols:(r+1)*cols], g)
				}
			}(k)
		}
		wg.Wait()
	}
	return w, s, f, nil
}

// q8Experts reads MXFP8 experts in pieces of a few experts and makes each row Q8.
func q8Experts(src qwen35.Source, t, scale remote, E, rows, cols int) (w, s []byte, err error) {
	w, s = make([]byte, E*rows*cols), make([]byte, E*rows*cols/16)
	const piece = 8
	for first := 0; first < E; first += piece {
		n := min(piece, E-first)
		vb, err := t.read(src, int64(first*rows*cols), int64(n*rows*cols))
		if err != nil {
			return nil, nil, err
		}
		sb, err := scale.read(src, int64(first*rows*cols/32), int64(n*rows*cols/32))
		if err != nil {
			return nil, nil, err
		}
		var wg sync.WaitGroup
		sem := make(chan struct{}, runtime.NumCPU())
		for r := range n * rows {
			sem <- struct{}{}
			wg.Add(1)
			go func(r int) {
				defer func() { <-sem; wg.Done() }()
				row := make([]float32, cols)
				for j := range row {
					row[j] = mxfp4.FP8(vb[r*cols+j]) * float32(math.Ldexp(1, int(sb[r*cols/32+j/32])-127))
				}
				o := first*rows + r
				mxfp4.QuantizeQ8(w[o*cols:(o+1)*cols], s[o*cols/16:(o+1)*cols/16], row)
			}(r)
		}
		wg.Wait()
	}
	return w, s, nil
}

// remote is a tensor of a safetensors file read through a qwen35.Source.
type remote struct {
	file    string
	base    int64   // where the file's data begins
	DType   string  `json:"dtype"`
	Shape   []int   `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}

func (t remote) size() int64 { return t.Offsets[1] - t.Offsets[0] }

// read reads bytes [off, off+n) of the tensor's data.
func (t remote) read(src qwen35.Source, off, n int64) ([]byte, error) {
	return src.ReadRange(t.file, t.base+t.Offsets[0]+off, n)
}

func readHeader(src qwen35.Source, file string) (map[string]remote, error) {
	b, err := src.ReadRange(file, 0, 8)
	if err != nil {
		return nil, err
	}
	n := int64(binary.LittleEndian.Uint64(b))
	if n <= 0 || n > 100<<20 {
		return nil, fmt.Errorf("inkling2: %s: a header of %d bytes", file, n)
	}
	hb, err := src.ReadRange(file, 8, n)
	if err != nil {
		return nil, err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(bytes.TrimRight(hb, " \x00"), &raw); err != nil {
		return nil, fmt.Errorf("inkling2: %s's header: %w", file, err)
	}
	out := map[string]remote{}
	for name, v := range raw {
		if name == "__metadata__" {
			continue
		}
		t := remote{file: file, base: 8 + n}
		if err := json.Unmarshal(v, &t); err != nil || len(t.Offsets) != 2 {
			return nil, fmt.Errorf("inkling2: %s: tensor %s: %v", file, name, err)
		}
		out[name] = t
	}
	return out, nil
}

func writeFile(path string, b []byte) error {
	if err := os.WriteFile(path+".tmp", b, 0o644); err != nil {
		return err
	}
	return os.Rename(path+".tmp", path)
}

var _ llm.HostDerived = (*Config)(nil)
