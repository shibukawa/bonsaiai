package qwen4

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// ReleaseExperts are the experts of a release on the disk (dir: its config.json, index and
// shards, bf16) as the host runs them (experts.ExpertRows): for a pack in internal/lowbit's
// formats encoded from the release's values, not from the MXFP4 of the derived checkpoint.
type ReleaseExperts struct {
	c     *Config
	dir   string
	where map[string]string // tensor → shard
	mu    sync.Mutex
	files map[string]*safetensors.File
}

var _ experts.ExpertRows = (*ReleaseExperts)(nil)

// OpenReleaseExperts opens the release in dir.
func OpenReleaseExperts(dir string) (*ReleaseExperts, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	c, err := ParseConfig(raw)
	if err != nil {
		return nil, err
	}
	idx, err := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json"))
	if err != nil {
		return nil, err
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(idx, &ix); err != nil {
		return nil, fmt.Errorf("qwen4: %s's index: %w", dir, err)
	}
	return &ReleaseExperts{c: c, dir: dir, where: ix.WeightMap, files: map[string]*safetensors.File{}}, nil
}

// Close closes the shards.
func (r *ReleaseExperts) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, f := range r.files {
		f.Close()
	}
	r.files = map[string]*safetensors.File{}
	return nil
}

func (r *ReleaseExperts) read(name string, begin, end int) ([]float32, error) {
	shard, ok := r.where[name]
	if !ok {
		return nil, fmt.Errorf("qwen4: %s is not in %s", name, r.dir)
	}
	r.mu.Lock()
	f := r.files[shard]
	if f == nil {
		var err error
		if f, err = safetensors.Open(filepath.Join(r.dir, shard)); err != nil {
			r.mu.Unlock()
			return nil, err
		}
		r.files[shard] = f
	}
	r.mu.Unlock()
	return f.Float32Range(name, begin, end)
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
