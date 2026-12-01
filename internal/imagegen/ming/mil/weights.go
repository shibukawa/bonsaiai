package mil

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein/mil"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// Weights reads Ming-Image's image parts under one set of names: "dit." and the transformer's
// (transformer/), "vae." and the VAE's (vae/), "mlp." and mlp/'s (the learned queries and the
// projections around the connector), "con." and the connector's (connector/). The DiT's query
// and key projections and their norms come with each head's rows permuted (flux2klein's
// RopePerm), so that the rotary embedding's pairs, Ming's (2i, 2i + 1), are
// blocks.ApplyRope's (i, i + head_dim / 2).
type Weights struct {
	files   []source
	headDim int
}

type source struct {
	prefix string
	f      *safetensors.File
	path   string
}

// OpenWeights opens root's transformer/, vae/, mlp/ and connector/ (each one file or the shards
// of an index.json) for heads of headDim; parts missing from root are left out.
func OpenWeights(root string, headDim int) (*Weights, error) {
	w := &Weights{headDim: headDim}
	for _, d := range []struct{ prefix, dir, file string }{
		{"dit.", "transformer", "diffusion_pytorch_model"},
		{"vae.", "vae", "diffusion_pytorch_model"},
		{"mlp.", "mlp", "model"},
		{"con.", "connector", "model"},
		{"vis.", "mllm", "model"}, // the vision tower and linear_proj (an edit's image)
	} {
		dir := filepath.Join(root, d.dir)
		if _, err := os.Stat(dir); err != nil {
			continue
		}
		paths, err := shards(dir, d.file)
		if errors.Is(err, fs.ErrNotExist) {
			continue // a folder of configs alone (an export's image/)
		}
		if err != nil {
			w.Close()
			return nil, err
		}
		for _, p := range paths {
			f, err := safetensors.Open(p)
			if errors.Is(err, fs.ErrNotExist) {
				continue // a shard not here (deleted after the conversion): Get says so when one of its tensors is asked for
			}
			if err != nil {
				w.Close()
				return nil, err
			}
			w.files = append(w.files, source{d.prefix, f, p})
		}
	}
	return w, nil
}

func shards(dir, base string) ([]string, error) {
	one := filepath.Join(dir, base+".safetensors")
	if _, err := os.Stat(one); err == nil {
		return []string{one}, nil
	}
	b, err := os.ReadFile(filepath.Join(dir, base+".safetensors.index.json"))
	if err != nil {
		return nil, fmt.Errorf("ming: %s holds no %s.safetensors: %w", dir, base, err) // wraps fs.ErrNotExist
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(b, &idx); err != nil {
		return nil, fmt.Errorf("ming: %s: %w", dir, err)
	}
	seen := map[string]bool{}
	var out []string
	for _, f := range idx.WeightMap {
		if !seen[f] {
			seen[f] = true
			out = append(out, filepath.Join(dir, f))
		}
	}
	sort.Strings(out)
	return out, nil
}

func (w *Weights) find(name string) (*source, string, error) {
	for i := range w.files {
		s := &w.files[i]
		if rest, ok := strings.CutPrefix(name, s.prefix); ok {
			if _, ok := s.f.Lookup(rest); ok {
				return s, rest, nil
			}
		}
	}
	return nil, "", fmt.Errorf("ming: no checkpoint holds %s", name)
}

// roped reports whether the DiT's tensor name has its rows in RopePerm's order.
func roped(name string) bool {
	if !strings.HasPrefix(name, "dit.") {
		return false
	}
	for _, s := range []string{"attention.to_q.", "attention.to_k.", "attention.norm_q.", "attention.norm_k."} {
		if strings.Contains(name, s) {
			return true
		}
	}
	return false
}

// Get returns a tensor as float32 and its shape.
func (w *Weights) Get(name string) ([]float32, []int, error) {
	s, full, err := w.find(name)
	if err != nil {
		return nil, nil, err
	}
	t, _ := s.f.Lookup(full)
	v, err := s.f.Float32(full)
	if err != nil {
		return nil, nil, err
	}
	shape := append([]int(nil), t.Shape...)
	if roped(name) {
		rows := shape[0]
		v = mil.PermuteRows(v, rows, w.headDim)
	}
	return v, shape, nil
}

// Rows returns rows [begin, end) of a matrix (not of a permuted one).
func (w *Weights) Rows(name string, begin, end int) ([]float32, error) {
	s, full, err := w.find(name)
	if err != nil {
		return nil, err
	}
	if roped(name) {
		return nil, fmt.Errorf("ming: %s is read whole (its rows are permuted)", name)
	}
	t, _ := s.f.Lookup(full)
	cols := 1
	for _, d := range t.Shape[1:] {
		cols *= d
	}
	return s.f.Float32Range(full, begin*cols, end*cols)
}

// Source names the checkpoints.
func (w *Weights) Source() string {
	var names []string
	for _, s := range w.files {
		names = append(names, filepath.Base(filepath.Dir(s.path))+"/"+filepath.Base(s.path))
	}
	return "safetensors " + strings.Join(names, ", ")
}

// Close closes the files.
func (w *Weights) Close() error {
	for _, s := range w.files {
		s.f.Close()
	}
	return nil
}
