package qwen4

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// DeriveKey is the key DeriveMXFP4 adds to config.json: what it did, and from what.
const DeriveKey = "bonsaiai_mxfp4"

// deriveFiles are the files besides config.json and the weights that DeriveMXFP4 copies when the
// source has them, by the name they are written as: the tokenizer is the release's compatible one
// (tokenizer-compat/), a tokenizer.json bonsaiai reads (the release's own is tiktoken's, with code
// of its own).
var deriveFiles = map[string]string{
	"tokenizer.json":         "tokenizer-compat/tokenizer.json",
	"tokenizer_config.json":  "tokenizer-compat/tokenizer_config.json",
	"chat_template.jinja":    "tokenizer-compat/chat_template.jinja",
	"generation_config.json": "generation_config.json",
	"LICENSE":                "LICENSE",
}

// dropped are what DeriveMXFP4 leaves out of the text model: the n-gram table and its buffers
// (written to NGramFile instead).
//
// DeriveVersion is that of what DeriveMXFP4 writes (llm.DeriveVersioned): 2 keeps the sparse
// attention's indexer (self_attn.indexer.*, the programs split at their attention compute its
// queries and keys, the host its choice), which 1 left out.
func (c *Config) DeriveVersion() int { return 2 }

var dropped = regexp.MustCompile(`\.ple\.ple_embedding\.`)

// DeriveMXFP4 writes into out a checkpoint of a Qwen4-MoE model whose experts are MXFP4, as
// Qwen3.6's (internal/llm/qwen35's DeriveMXFP4: a layer's gate_up_proj and down_proj become
// gpt-oss's tensors, the gate's and the up projection's rows interleaved), and the n-gram table
// beside it (NGramFile, WriteNGramTable). The vision encoder, the multi-token prediction layer
// and the n-gram table's shards are left out: of the release's 114 GB, the experts'
// 64 GB become 17 and the table's 41 become 10.9.
//
// It writes a file a layer and one of the rest, each whole or not at all, skips the files there
// already, and the table goes on where it stopped: a run cut off goes on. The index, config.json
// (with DeriveKey, last) and the tokenizer come after.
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
		return fmt.Errorf("qwen4: model.safetensors.index.json: %w", err)
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	// the n-gram table first: the longest read, and one that goes on where it stopped
	if c.NGramLayer() >= 0 {
		if _, err := os.Stat(filepath.Join(out, NGramFile)); err != nil {
			if err := WriteNGramTable(src, filepath.Join(out, NGramFile), log); err != nil {
				return err
			}
		}
	}
	headers := map[string]*header{}
	layerRe := regexp.MustCompile(`^` + regexp.QuoteMeta(c.prefix()) + `layers\.(\d+)\.`)
	groups := map[string][]tensorAt{}
	names := slices.Sorted(func(yield func(string) bool) {
		for n := range ix.WeightMap {
			if !yield(n) {
				return
			}
		}
	})
	for _, name := range names {
		if !strings.HasPrefix(name, c.prefix()) && name != "lm_head.weight" || strings.HasPrefix(name, "model.visual.") || strings.HasPrefix(name, "mtp.") || dropped.MatchString(name) {
			continue
		}
		file := ix.WeightMap[name]
		h := headers[file]
		if h == nil {
			if h, err = readHeader(src, file); err != nil {
				return err
			}
			headers[file] = h
		}
		t, ok := h.tensors[name]
		if !ok {
			return fmt.Errorf("qwen4: %s is not in %s", name, file)
		}
		g := "model-rest.safetensors"
		if m := layerRe.FindStringSubmatch(name); m != nil {
			l, _ := strconv.Atoi(m[1])
			g = fmt.Sprintf("model-layer-%02d.safetensors", l)
		}
		groups[g] = append(groups[g], tensorAt{name: name, file: file, base: h.base, t: t})
	}
	outNames := slices.Sorted(func(yield func(string) bool) {
		for g := range groups {
			if !yield(g) {
				return
			}
		}
	})
	weightMap := map[string]string{}
	var total int64
	start := time.Now()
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
		outs, err := c.deriveGroup(src, groups[g])
		if err != nil {
			return fmt.Errorf("qwen4: %s: %w", g, err)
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
	for name, from := range deriveFiles {
		b, err := src.ReadFile(from)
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
	cfg[DeriveKey] = map[string]any{"from": from, "experts": "mxfp4 (gate and up interleaved, the gate the even rows; bonsaiai-dev mxfp4)",
		"dropped": []string{"model.visual.", "mtp.", "ple.ple_embedding. (in " + NGramFile + ")"}}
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
func IsDerived(raw []byte) bool {
	var m map[string]json.RawMessage
	if json.Unmarshal(raw, &m) != nil {
		return false
	}
	_, ok := m[DeriveKey]
	return ok
}

var _ llm.HostDerived = (*Config)(nil)

// Derive writes the checkpoint with the experts in MXFP4 and the n-gram table (DeriveMXFP4) of
// the Hugging Face repository repo into dir (llm.HostDerived), read over HTTP; a dir with its
// config.json is whole, and left as it is.
func (c *Config) Derive(ctx context.Context, repo, dir string, log io.Writer) error {
	if raw, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil && IsDerived(raw) {
		return nil
	}
	fmt.Fprintf(log, "%s: writing a checkpoint with its experts in MXFP4 and its n-gram table in 4 bits into %s, read from Hugging Face a piece at a time (110 GB read, 29 GB written)\n", repo, dir)
	base, rev, _ := strings.Cut(repo, "@")
	return DeriveMXFP4(NewHTTPSource(ctx, base, rev), "hf:"+repo, dir, log)
}

// NewHTTPSource is a Hugging Face repository read with Range requests, each over an HTTP/1.1
// connection of its own: over HTTP/2 the reads share one connection, whose speed is a range's
// (about 3 MB/s from Hugging Face), where connections of their own add up.
func NewHTTPSource(ctx context.Context, repo, revision string) *qwen35.HTTPSource {
	s := qwen35.NewHTTPSource(ctx, repo)
	s.Revision = revision
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.Protocols = new(http.Protocols)
	t.Protocols.SetHTTP1(true)
	t.TLSClientConfig = &tls.Config{NextProtos: []string{"http/1.1"}} // the clone's offers h2
	t.MaxIdleConnsPerHost = 16
	s.Client = &http.Client{Transport: t}
	return s
}

func writeFile(path string, b []byte) error {
	if err := os.WriteFile(path+".tmp", b, 0o644); err != nil {
		return err
	}
	return os.Rename(path+".tmp", path)
}

// deriveGroup is the tensors of one output file: the experts in MXFP4, the others as they are.
func (c *Config) deriveGroup(src qwen35.Source, ts []tensorAt) ([]safetensors.Out, error) {
	sort.Slice(ts, func(a, b int) bool { return ts[a].name < ts[b].name })
	var outs []safetensors.Out
	add := func(name, dtype string, shape []int, b []byte) {
		outs = append(outs, safetensors.Out{Name: name, DType: dtype, Shape: shape, Size: int64(len(b)), Data: bytesReader(b)})
	}
	E, H, I := c.NumExperts, c.HiddenSize, c.MoEIntermediate
	for _, t := range ts {
		switch {
		case strings.HasSuffix(t.name, ".mlp.experts.gate_up_proj"):
			if !slices.Equal(t.t.Shape, []int{E, 2 * I, H}) {
				return nil, fmt.Errorf("%s is %v, want [%d %d %d]", t.name, t.t.Shape, E, 2*I, H)
			}
			w, e, err := c.encodeExperts(src, t, 2*I, H, true)
			if err != nil {
				return nil, err
			}
			add(t.name+"_blocks", "U8", []int{E, 2 * I, H / 32, 16}, w)
			add(t.name+"_scales", "U8", []int{E, 2 * I, H / 32}, e)
		case strings.HasSuffix(t.name, ".mlp.experts.down_proj"):
			if !slices.Equal(t.t.Shape, []int{E, H, I}) {
				return nil, fmt.Errorf("%s is %v, want [%d %d %d]", t.name, t.t.Shape, E, H, I)
			}
			w, e, err := c.encodeExperts(src, t, H, I, false)
			if err != nil {
				return nil, err
			}
			add(t.name+"_blocks", "U8", []int{E, H, I / 32, 16}, w)
			add(t.name+"_scales", "U8", []int{E, H, I / 32}, e)
		default:
			b, err := t.read(src, 0, t.t.Offsets[1]-t.t.Offsets[0])
			if err != nil {
				return nil, err
			}
			add(t.name, t.t.DType, t.t.Shape, b)
		}
	}
	return outs, nil
}

// encodeExperts reads an experts tensor (experts, rows, cols) in pieces of a few experts, a few
// at a time, and encodes each row in MXFP4; with gateUp row j of the gate (row j) and of the up
// projection (row rows/2 + j) become rows 2j and 2j+1.
func (c *Config) encodeExperts(src qwen35.Source, t tensorAt, rows, cols int, gateUp bool) (w, e []byte, err error) {
	E := c.NumExperts
	es := dtypeSize(t.t.DType)
	if es == 0 {
		return nil, nil, fmt.Errorf("%s: dtype %s", t.name, t.t.DType)
	}
	per := int64(rows) * int64(cols) * int64(es)
	const piece = 4 // experts a read: 16 MB of a layer's gate_up_proj in bf16
	w, e = make([]byte, E*rows*cols/2), make([]byte, E*rows*cols/32)
	type job struct{ first, n int }
	var jobs []job
	for first := 0; first < E; first += piece {
		jobs = append(jobs, job{first, min(piece, E-first)})
	}
	err = syncx.ForEachAll(context.Background(), ngramWindow, jobs, func(_ context.Context, j job) error {
		b, err := t.read(src, int64(j.first)*per, int64(j.n)*per)
		if err != nil {
			return err
		}
		encodePiece(b, t.t.DType, j.first, j.n, rows, cols, gateUp, w, e)
		return nil
	})
	return w, e, err
}

// encodePiece encodes experts first.. of n from their raw values b over the CPU's cores.
func encodePiece(b []byte, dtype string, first, n, rows, cols int, gateUp bool, w, e []byte) {
	var wg sync.WaitGroup
	sem := make(chan struct{}, runtime.NumCPU())
	es := dtypeSize(dtype)
	for k := range n {
		sem <- struct{}{}
		wg.Add(1)
		go func(k int) {
			defer func() { <-sem; wg.Done() }()
			row := make([]float32, cols)
			for r := range rows {
				at := (k*rows + r) * cols * es
				decodeRow(row, b[at:at+cols*es], dtype)
				dst := r
				if gateUp {
					if half := rows / 2; r < half {
						dst = 2 * r
					} else {
						dst = 2*(r-half) + 1
					}
				}
				o := ((first+k)*rows + dst) * cols
				mxfp4.Encode(w[o/2:(o+cols)/2], e[o/32:(o+cols)/32], row)
			}
		}(k)
	}
	wg.Wait()
}

func bytesReader(b []byte) io.Reader { return bytes.NewReader(b) }

// MTPFile is the file beside a derived checkpoint that holds the multi-token prediction layer
// (DeriveMTP): not one of the checkpoint's own files (its index does not name it, and the
// model's programs are converted as without it), made when the layer's program is converted.
const MTPFile = "model-mtp.safetensors"

// DeriveMTP writes into out, as MTPFile, the multi-token prediction layer of a Qwen4-MoE release
// (mtp.*, which DeriveMXFP4 leaves out): its experts in MXFP4 as a layer's, its other tensors as
// they are, and the model's output layer, which the layer shares (lm_head.weight, or the
// embedding table when they are tied): what the layer's program is converted from, alone. Of
// Qwen4-35B-A3B 2.7 GB are read and 1.55 GB written. A file there already is left as it is.
func DeriveMTP(src qwen35.Source, out string, log io.Writer) error {
	path := filepath.Join(out, MTPFile)
	if f, err := safetensors.Open(path); err == nil {
		f.Close()
		return nil
	}
	raw, err := src.ReadFile("config.json")
	if err != nil {
		return err
	}
	m, err := ParseMTP(raw)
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
		return fmt.Errorf("qwen4: model.safetensors.index.json: %w", err)
	}
	headers := map[string]*header{}
	var ts []tensorAt
	for name, file := range ix.WeightMap {
		if !strings.HasPrefix(name, mtpPrefix) && name != m.Head() {
			continue
		}
		h := headers[file]
		if h == nil {
			if h, err = readHeader(src, file); err != nil {
				return err
			}
			headers[file] = h
		}
		t, ok := h.tensors[name]
		if !ok {
			return fmt.Errorf("qwen4: %s is not in %s", name, file)
		}
		ts = append(ts, tensorAt{name: name, file: file, base: h.base, t: t})
	}
	if len(ts) < 2 {
		return fmt.Errorf("qwen4: the release has no multi-token prediction layer (%s*)", mtpPrefix)
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	start := time.Now()
	outs, err := m.c.deriveGroup(src, ts)
	if err != nil {
		return fmt.Errorf("qwen4: %s: %w", MTPFile, err)
	}
	var size int64
	for _, o := range outs {
		size += o.Size
	}
	if err := safetensors.Write(path, outs, map[string]string{"format": "pt"}); err != nil {
		return err
	}
	fmt.Fprintf(log, "%s: %d tensors, %.2f GB in %.0f s\n", MTPFile, len(outs), float64(size)/1e9, time.Since(start).Seconds())
	return nil
}

// SideWeights writes the layer's weights beside the derived checkpoint in dir (DeriveMTP, from
// the Hugging Face repository repo, read over HTTP) unless they are there, and returns the file:
// what its program is converted from, in place of the model's checkpoint (chat.sideWeights).
func (m *MTP) SideWeights(ctx context.Context, repo, dir string, log io.Writer) (string, error) {
	path := filepath.Join(dir, MTPFile)
	if _, err := os.Stat(path); err == nil {
		return path, nil
	}
	fmt.Fprintf(log, "%s: writing its multi-token prediction layer into %s, read from Hugging Face (2.7 GB read, 1.55 GB written)\n", repo, path)
	base, rev, _ := strings.Cut(repo, "@")
	return path, DeriveMTP(NewHTTPSource(ctx, base, rev), dir, log)
}
