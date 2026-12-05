package qwen4

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
)

// ReleaseExperts are the experts of a release (bf16) as the host runs them (experts.ExpertRows),
// read from src (a directory, or Hugging Face with Range requests): for a pack in
// internal/lowbit's formats encoded from the release's values, not from the MXFP4 of the derived
// checkpoint.
type ReleaseExperts struct {
	c     *Config
	src   qwen35.Source
	where map[string]string // tensor → shard
	mu    sync.Mutex
	heads map[string]*header
}

var (
	_ experts.ExpertRows = (*ReleaseExperts)(nil)
	_ llm.HostLowbit     = (*Config)(nil)
)

// NewReleaseExperts reads the release's config and index from src.
func NewReleaseExperts(src qwen35.Source) (*ReleaseExperts, error) {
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
		return nil, fmt.Errorf("qwen4: the release's index: %w", err)
	}
	return &ReleaseExperts{c: c, src: src, where: ix.WeightMap, heads: map[string]*header{}}, nil
}

// OpenReleaseExperts is NewReleaseExperts of the release in dir.
func OpenReleaseExperts(dir string) (*ReleaseExperts, error) {
	return NewReleaseExperts(qwen35.DirSource(dir))
}

// LowbitRows are the experts of the release of repo (llm.HostLowbit): from local, the release's
// directory, when it has the release's shards, else from Hugging Face.
func (c *Config) LowbitRows(ctx context.Context, repo, local string) (experts.ExpertRows, error) {
	if whole(local) {
		return OpenReleaseExperts(local)
	}
	base, rev, _ := strings.Cut(repo, "@")
	return NewReleaseExperts(NewHTTPSource(ctx, base, rev))
}

// whole reports whether dir has a sharded checkpoint's index and every shard it names.
func whole(dir string) bool {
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
	seen := map[string]bool{}
	for _, f := range ix.WeightMap {
		if !seen[f] {
			if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
				return false
			}
			seen[f] = true
		}
	}
	return true
}

// read reads elements [begin, end) of a tensor as float32.
func (r *ReleaseExperts) read(name string, begin, end int) ([]float32, error) {
	file, ok := r.where[name]
	if !ok {
		return nil, fmt.Errorf("qwen4: %s is not in the release", name)
	}
	r.mu.Lock()
	h := r.heads[file]
	if h == nil {
		var err error
		if h, err = readHeader(r.src, file); err != nil {
			r.mu.Unlock()
			return nil, err
		}
		r.heads[file] = h
	}
	r.mu.Unlock()
	t, ok := h.tensors[name]
	if !ok {
		return nil, fmt.Errorf("qwen4: %s is not in %s", name, file)
	}
	es := dtypeSize(t.DType)
	if es == 0 {
		return nil, fmt.Errorf("qwen4: %s: dtype %s", name, t.DType)
	}
	b, err := tensorAt{name: name, file: file, base: h.base, t: t}.read(r.src, int64(begin*es), int64((end-begin)*es))
	if err != nil {
		return nil, err
	}
	v := make([]float32, end-begin)
	decodeRow(v, b, t.DType)
	return v, nil
}

// GateUp is expert e of layer l's gate_up_proj, the gate's row j (row j of the release's) at 2j
// and the up's (row inter + j) at 2j+1, as DeriveMXFP4 writes them.
func (r *ReleaseExperts) GateUp(l, e int, dst []float32) error {
	H, I := r.c.HiddenSize, r.c.MoEIntermediate
	if len(dst) != 2*I*H {
		return fmt.Errorf("qwen4: %d values for a gate_up_proj of %d x %d", len(dst), 2*I, H)
	}
	v, err := r.read(r.c.layer(l)+"mlp.experts.gate_up_proj", e*2*I*H, (e+1)*2*I*H)
	if err != nil {
		return err
	}
	for j := range I {
		copy(dst[2*j*H:(2*j+1)*H], v[j*H:(j+1)*H])
		copy(dst[(2*j+1)*H:(2*j+2)*H], v[(I+j)*H:(I+j+1)*H])
	}
	return nil
}

// Down is expert e of layer l's down_proj.
func (r *ReleaseExperts) Down(l, e int, dst []float32) error {
	H, I := r.c.HiddenSize, r.c.MoEIntermediate
	if len(dst) != H*I {
		return fmt.Errorf("qwen4: %d values for a down_proj of %d x %d", len(dst), H, I)
	}
	v, err := r.read(r.c.layer(l)+"mlp.experts.down_proj", e*H*I, (e+1)*H*I)
	if err != nil {
		return err
	}
	copy(dst, v)
	return nil
}

// Close lets the release go (nothing is held open: a directory's files are read by name).
func (r *ReleaseExperts) Close() error { return nil }

var _ io.Closer = (*ReleaseExperts)(nil)
