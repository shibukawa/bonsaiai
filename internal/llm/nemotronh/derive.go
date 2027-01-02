package nemotronh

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
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/syncx"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

var (
	_ llm.HostDerived     = (*Config)(nil)
	_ llm.DeriveVersioned = (*Config)(nil)
	_ llm.HostLowbit      = (*Config)(nil)
)

// DeriveVersion is that of what DeriveMXFP4 writes (llm.DeriveVersioned).
func (c *Config) DeriveVersion() int { return 1 }

// IsConfig reports whether config.json (raw) is of a Nemotron-H model.
func IsConfig(raw []byte) bool {
	var top struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &top) == nil && top.ModelType == "nemotron_h"
}

// Derive writes the checkpoint with the experts in MXFP4 (DeriveMXFP4) of the Hugging Face
// repository repo into dir (llm.HostDerived), read over HTTP a layer at a time; a dir with its
// config.json is whole, and left as it is.
func (c *Config) Derive(ctx context.Context, repo, dir string, log io.Writer) error {
	if raw, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil && qwen35.IsDerived(raw) {
		return nil
	}
	fmt.Fprintf(log, "%s: writing a checkpoint with its experts in MXFP4 into %s, read from Hugging Face a layer at a time (63 GB read, 20 GB written)\n", repo, dir)
	base, rev, _ := strings.Cut(repo, "@")
	return DeriveMXFP4(qwen4.NewHTTPSource(ctx, base, rev), "hf:"+repo, dir, log)
}

// DeriveMXFP4 writes into out a checkpoint of a Nemotron-H model whose routed experts are MXFP4,
// which the host runs as they are (Config.HostExperts): the release's are bf16, 58.7 GB of
// Nemotron-Labs-Cascade-3-30B-A3B's 63, more than a 16 GB machine can map, and as MXFP4 15.6 GB. A
// layer's experts (experts.N.up_proj and down_proj, a tensor an expert) become a tensor of the
// layer's experts each, experts.up_proj_blocks (experts, inter, hidden/32, 16) and _scales, and
// experts.down_proj_blocks and _scales, every row in blocks of 32 values with a power of two
// scale (mxfp4.Encode). Every other tensor is copied as it is.
//
// It writes a file a layer (model-layer-NN.safetensors) and one of the rest, each whole or not at
// all, and skips the files there already: a run cut off goes on where it stopped. The index,
// config.json (with qwen35.DeriveKey) and qwen35.DeriveFiles come last.
func DeriveMXFP4(src qwen35.Source, from, out string, log io.Writer) error {
	raw, err := src.ReadFile("config.json")
	if err != nil {
		return err
	}
	c, err := ParseConfig(raw)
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
		return fmt.Errorf("nemotronh: model.safetensors.index.json: %w", err)
	}
	rel := &release{c: c, src: src, where: ix.WeightMap, heads: map[string]*header{}}
	layerRe := regexp.MustCompile(`^backbone\.layers\.(\d+)\.`)
	expertRe := regexp.MustCompile(`\.mixer\.experts\.\d+\.(up|down)_proj\.weight$`)
	groups := map[string][]string{}
	for name := range ix.WeightMap {
		if expertRe.MatchString(name) {
			continue // written a layer's experts at a time
		}
		g := "model-rest.safetensors"
		if m := layerRe.FindStringSubmatch(name); m != nil {
			var l int
			fmt.Sscan(m[1], &l)
			g = fmt.Sprintf("model-layer-%02d.safetensors", l)
		}
		groups[g] = append(groups[g], name)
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
	for i, g := range outNames {
		names := groups[g]
		sort.Strings(names)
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
		var outs []safetensors.Out
		for _, n := range names {
			t, err := rel.tensor(n)
			if err != nil {
				return err
			}
			b, err := t.read(src, 0, t.t.Offsets[1]-t.t.Offsets[0])
			if err != nil {
				return err
			}
			outs = append(outs, safetensors.Out{Name: n, DType: t.t.DType, Shape: t.t.Shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
		}
		if m := layerRe.FindStringSubmatch(names[0]); m != nil {
			var l int
			fmt.Sscan(m[1], &l)
			if c.Kind(l) == MoELayer {
				eo, err := rel.encodeLayer(l)
				if err != nil {
					return fmt.Errorf("nemotronh: layer %d's experts: %w", l, err)
				}
				outs = append(outs, eo...)
			}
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
	ib, err := json.MarshalIndent(map[string]any{"metadata": map[string]any{"total_size": total}, "weight_map": weightMap}, "", "  ")
	if err != nil {
		return err
	}
	if err := writeFile(filepath.Join(out, "model.safetensors.index.json"), ib); err != nil {
		return err
	}
	for _, f := range qwen35.DeriveFiles {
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
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return err
	}
	cfg[qwen35.DeriveKey] = map[string]any{"from": from, "experts": "mxfp4 (a layer's experts up_proj and down_proj stacked; bonsaiai-dev mxfp4)"}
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

// encodeLayer is layer l's experts in MXFP4, the tensors HostExperts names, read a few experts at
// a time.
func (r *release) encodeLayer(l int) ([]safetensors.Out, error) {
	c := r.c
	E, H, I := c.NumExperts, c.HiddenSize, c.MoEIntermediate
	uw, ue := make([]byte, E*I*H/2), make([]byte, E*I*H/32)
	dw, de := make([]byte, E*H*I/2), make([]byte, E*H*I/32)
	n := c.ExpertNames(l)
	const workers = 8 // reads at a time: a range of Hugging Face's comes at about 20 MB/s
	err := syncx.ForEachIndexAll(context.Background(), workers, E, func(_ context.Context, e int) error {
		for _, p := range []struct {
			name       string
			rows, cols int
			w, s       []byte
		}{{n.Up(e), I, H, uw, ue}, {n.Down(e), H, I, dw, de}} {
			v, err := r.read(p.name, 0, p.rows*p.cols)
			if err != nil {
				return err
			}
			encodeRows(v, e, p.rows, p.cols, p.w, p.s)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	h := c.HostExperts(l)
	out := func(name string, shape []int, b []byte) safetensors.Out {
		return safetensors.Out{Name: name, DType: "U8", Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)}
	}
	return []safetensors.Out{
		out(h.GateUpBlocks, []int{E, I, H / 32, 16}, uw), out(h.GateUpScales, []int{E, I, H / 32}, ue),
		out(h.DownBlocks, []int{E, H, I / 32, 16}, dw), out(h.DownScales, []int{E, H, I / 32}, de),
	}, nil
}

// encodeRows encodes expert e's rows (rows x cols values v) in MXFP4 into w and s over the CPU's
// cores.
func encodeRows(v []float32, e, rows, cols int, w, s []byte) {
	var wg sync.WaitGroup
	per := (rows + runtime.NumCPU() - 1) / runtime.NumCPU()
	for lo := 0; lo < rows; lo += per {
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			for r := lo; r < hi; r++ {
				o := (e*rows + r) * cols
				mxfp4.Encode(w[o/2:(o+cols)/2], s[o/32:(o+cols)/32], v[r*cols:(r+1)*cols])
			}
		}(lo, min(lo+per, rows))
	}
	wg.Wait()
}

// LowbitRows are the experts of the release of repo (llm.HostLowbit), for a pack in
// internal/lowbit's formats encoded from the release's values: from local, the release's
// directory, when it has the release's shards, else from Hugging Face.
func (c *Config) LowbitRows(ctx context.Context, repo, local string) (experts.ExpertRows, error) {
	var src qwen35.Source = qwen35.DirSource(local)
	if _, err := os.Stat(filepath.Join(local, "model.safetensors.index.json")); err != nil || !wholeDir(local) {
		base, rev, _ := strings.Cut(repo, "@")
		src = qwen4.NewHTTPSource(ctx, base, rev)
	}
	return OpenRelease(src)
}

// wholeDir reports whether dir has every shard its index names.
func wholeDir(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json"))
	if err != nil {
		return false
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if json.Unmarshal(raw, &ix) != nil || len(ix.WeightMap) == 0 {
		return false
	}
	for _, f := range ix.WeightMap {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			return false
		}
	}
	return true
}

// OpenRelease reads the release's config and index from src: its experts as the host runs them
// (experts.ExpertRows).
func OpenRelease(src qwen35.Source) (experts.ExpertRows, error) {
	raw, err := src.ReadFile("config.json")
	if err != nil {
		return nil, err
	}
	c, err := ParseConfig(raw)
	if err != nil {
		return nil, err
	}
	idx, err := src.ReadFile("model.safetensors.index.json")
	if err != nil {
		return nil, err
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(idx, &ix); err != nil {
		return nil, fmt.Errorf("nemotronh: the release's index: %w", err)
	}
	return &release{c: c, src: src, where: ix.WeightMap, heads: map[string]*header{}}, nil
}

// release is a release's tensors, read from its shards by name.
type release struct {
	c     *Config
	src   qwen35.Source
	where map[string]string // tensor → shard
	mu    sync.Mutex
	heads map[string]*header
}

// GateUp is expert e of layer l's up projection (experts.ActReLU2: no gate), inter rows of hidden.
func (r *release) GateUp(l, e int, dst []float32) error {
	H, I := r.c.HiddenSize, r.c.MoEIntermediate
	if len(dst) != I*H {
		return fmt.Errorf("nemotronh: %d values for an up_proj of %d x %d", len(dst), I, H)
	}
	v, err := r.read(r.c.ExpertNames(l).Up(e), 0, I*H)
	if err != nil {
		return err
	}
	copy(dst, v)
	return nil
}

// Down is expert e of layer l's down projection.
func (r *release) Down(l, e int, dst []float32) error {
	H, I := r.c.HiddenSize, r.c.MoEIntermediate
	if len(dst) != H*I {
		return fmt.Errorf("nemotronh: %d values for a down_proj of %d x %d", len(dst), H, I)
	}
	v, err := r.read(r.c.ExpertNames(l).Down(e), 0, H*I)
	if err != nil {
		return err
	}
	copy(dst, v)
	return nil
}

// Close lets the release go (nothing is held open).
func (r *release) Close() error { return nil }

type header struct {
	base    int64 // where the data begins
	tensors map[string]stTensor
}

type stTensor struct {
	DType   string  `json:"dtype"`
	Shape   []int   `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}

type tensorAt struct {
	file string
	base int64
	t    stTensor
}

func (t tensorAt) read(src qwen35.Source, off, n int64) ([]byte, error) {
	return src.ReadRange(t.file, t.base+t.t.Offsets[0]+off, n)
}

// tensor finds a tensor in its shard, the shard's header read once.
func (r *release) tensor(name string) (tensorAt, error) {
	file, ok := r.where[name]
	if !ok {
		return tensorAt{}, fmt.Errorf("nemotronh: %s is not in the release", name)
	}
	r.mu.Lock()
	h := r.heads[file]
	if h == nil {
		var err error
		if h, err = readHeader(r.src, file); err != nil {
			r.mu.Unlock()
			return tensorAt{}, err
		}
		r.heads[file] = h
	}
	r.mu.Unlock()
	t, ok := h.tensors[name]
	if !ok {
		return tensorAt{}, fmt.Errorf("nemotronh: %s is not in %s", name, file)
	}
	return tensorAt{file: file, base: h.base, t: t}, nil
}

// read reads elements [begin, end) of a tensor as float32.
func (r *release) read(name string, begin, end int) ([]float32, error) {
	t, err := r.tensor(name)
	if err != nil {
		return nil, err
	}
	es := 0
	switch t.t.DType {
	case "BF16", "F16":
		es = 2
	case "F32":
		es = 4
	default:
		return nil, fmt.Errorf("nemotronh: %s: dtype %s", name, t.t.DType)
	}
	if n := t.t.Offsets[1] - t.t.Offsets[0]; int64(end*es) > n {
		return nil, fmt.Errorf("nemotronh: %s: elements to %d of %d", name, end, n/int64(es))
	}
	b, err := t.read(r.src, int64(begin*es), int64((end-begin)*es))
	if err != nil {
		return nil, err
	}
	v := make([]float32, end-begin)
	switch t.t.DType {
	case "BF16":
		for i := range v {
			v[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
		}
	case "F16":
		vecops.F16ToF32(v, b)
	case "F32":
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
	}
	return v, nil
}

func readHeader(src qwen35.Source, file string) (*header, error) {
	b, err := src.ReadRange(file, 0, 8)
	if err != nil {
		return nil, err
	}
	n := int64(binary.LittleEndian.Uint64(b))
	if n <= 0 || n > 100<<20 {
		return nil, fmt.Errorf("nemotronh: %s: a header of %d bytes", file, n)
	}
	hb, err := src.ReadRange(file, 8, n)
	if err != nil {
		return nil, err
	}
	var all map[string]json.RawMessage
	if err := json.Unmarshal(bytes.TrimRight(hb, " \x00"), &all); err != nil {
		return nil, fmt.Errorf("nemotronh: %s's header: %w", file, err)
	}
	h := &header{base: 8 + n, tensors: map[string]stTensor{}}
	for name, v := range all {
		if name == "__metadata__" {
			continue
		}
		var t stTensor
		if err := json.Unmarshal(v, &t); err != nil || len(t.Offsets) != 2 {
			return nil, fmt.Errorf("nemotronh: %s: tensor %s: %v", file, name, err)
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
