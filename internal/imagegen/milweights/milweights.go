// Package milweights reads a Diffusers repository's checkpoints (a folder per part, each one
// safetensors file or the shards of an index.json) under one set of names, PREFIX and the part's
// own: what the image models' MIL conversions (flux2klein/mil, flux3klein/mil, ming/mil) read their
// weights through. A model's Weights adds its own on top: the parts of fused matrices, and the
// rows of the query and key projections in RopePerm's order (PermuteRows).
package milweights

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// Dir is a part of a repository: its tensors are named Prefix and their names in Dir's
// Base.safetensors (or the shards of Base.safetensors.index.json).
type Dir struct{ Prefix, Dir, Base string }

// Options are how Open reads a repository.
type Options struct {
	// Pkg names the model in errors ("flux2klein").
	Pkg string
	// SkipMissing leaves out a part's folder that holds no checkpoint (a folder of configs alone)
	// and the shards that are not there (Find says so when one of their tensors is asked for);
	// else Open fails.
	SkipMissing bool
}

// Store is the open checkpoints of a repository.
type Store struct {
	files []source
	pkg   string
}

type source struct {
	prefix string
	f      *safetensors.File
	path   string
}

// Open opens root's parts dirs; those whose folder is missing from root are left out (a check of
// one part).
func Open(root string, dirs []Dir, o Options) (*Store, error) {
	s := &Store{pkg: o.Pkg}
	for _, d := range dirs {
		dir := filepath.Join(root, d.Dir)
		if _, err := os.Stat(dir); err != nil {
			continue
		}
		paths, err := s.shards(dir, d.Base)
		if o.SkipMissing && errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			s.Close()
			return nil, err
		}
		for _, p := range paths {
			f, err := safetensors.Open(p)
			if o.SkipMissing && errors.Is(err, fs.ErrNotExist) {
				continue
			}
			if err != nil {
				s.Close()
				return nil, err
			}
			s.files = append(s.files, source{d.Prefix, f, p})
		}
	}
	return s, nil
}

// shards are the safetensors files of dir: base.safetensors, or those base.safetensors.index.json
// names, in order.
func (s *Store) shards(dir, base string) ([]string, error) {
	one := filepath.Join(dir, base+".safetensors")
	if _, err := os.Stat(one); err == nil {
		return []string{one}, nil
	}
	b, err := os.ReadFile(filepath.Join(dir, base+".safetensors.index.json"))
	if err != nil {
		return nil, fmt.Errorf("%s: %s holds no %s.safetensors: %w", s.pkg, dir, base, err) // wraps fs.ErrNotExist
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(b, &idx); err != nil {
		return nil, fmt.Errorf("%s: %s: %w", s.pkg, dir, err)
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

// Find is the file that holds name and the tensor's name in it.
func (s *Store) Find(name string) (*safetensors.File, string, error) {
	for _, src := range s.files {
		if rest, ok := strings.CutPrefix(name, src.prefix); ok {
			if _, ok := src.f.Lookup(rest); ok {
				return src.f, rest, nil
			}
		}
	}
	return nil, "", fmt.Errorf("%s: no checkpoint holds %s", s.pkg, name)
}

// Has reports whether a checkpoint holds name.
func (s *Store) Has(name string) bool {
	_, _, err := s.Find(name)
	return err == nil
}

// Float32 returns the tensor name as float32 and its shape (a copy of the file's).
func (s *Store) Float32(name string) ([]float32, []int, error) {
	f, full, err := s.Find(name)
	if err != nil {
		return nil, nil, err
	}
	t, _ := f.Lookup(full)
	v, err := f.Float32(full)
	if err != nil {
		return nil, nil, err
	}
	return v, append([]int(nil), t.Shape...), nil
}

// Rows returns rows [begin, end) of the tensor name (a row: the product of its other dimensions).
func (s *Store) Rows(name string, begin, end int) ([]float32, error) {
	f, full, err := s.Find(name)
	if err != nil {
		return nil, err
	}
	t, _ := f.Lookup(full)
	cols := 1
	for _, d := range t.Shape[1:] {
		cols *= d
	}
	return f.Float32Range(full, begin*cols, end*cols)
}

// Source names the checkpoints (PART/FILE, comma separated).
func (s *Store) Source() string {
	var names []string
	for _, src := range s.files {
		names = append(names, filepath.Base(filepath.Dir(src.path))+"/"+filepath.Base(src.path))
	}
	return "safetensors " + strings.Join(names, ", ")
}

// Close closes the files.
func (s *Store) Close() error {
	for _, src := range s.files {
		src.f.Close()
	}
	return nil
}

// RopePerm is the order of a head's d values that makes the rotary pairs (2i, 2i + 1) of FLUX's
// and Ming's blocks.ApplyRope's (i, i + d/2): new position i holds old 2i, new i + d/2 old 2i + 1.
func RopePerm(d int) []int {
	p := make([]int, d)
	for i := 0; i < d/2; i++ {
		p[i], p[i+d/2] = 2*i, 2*i+1
	}
	return p
}

// PermuteRows is v (rows x cols, rows a multiple of d) with each block of d rows in RopePerm's
// order.
func PermuteRows(v []float32, rows, d int) []float32 {
	cols := len(v) / rows
	p := RopePerm(d)
	out := make([]float32, len(v))
	for h := 0; h < rows/d; h++ {
		for i, j := range p {
			copy(out[(h*d+i)*cols:(h*d+i+1)*cols], v[(h*d+j)*cols:(h*d+j+1)*cols])
		}
	}
	return out
}
