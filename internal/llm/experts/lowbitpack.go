package experts

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"maps"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/lowbit"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// ExpertRows give a layer's experts' weights in floats as the host runs them: from a release in
// bf16, for a pack in internal/lowbit's formats (WriteLowbitPack).
type ExpertRows interface {
	// GateUp writes expert e of layer l's gate and up products (2·inter rows of hidden, the
	// gate's row j at 2j and the up's at 2j+1, as MXFP4's tensors hold them), or of experts
	// without a gate (ActReLU2) the up's inter rows, into dst.
	GateUp(l, e int, dst []float32) error
	// Down writes its down products (hidden rows of inter) into dst.
	Down(l, e int, dst []float32) error
}

// LowbitPlan is the formats of a layer's gate and up and of its down products, nil for MXFP4
// (the tensors of rec's checkpoint as they are).
type LowbitPlan map[int][2]*lowbit.Format

// ParseLowbitPlan reads a plan as "FIRST-LAST:GATEUP/DOWN,…" (formats by internal/lowbit's
// names, or mxfp4), the layers it does not name in MXFP4: Unsloth's UD-IQ2_XXS of Qwen4-35B-A3B
// in this package's formats is "0-23:q2k/q3k,24-39:q3k/q3k".
func ParseLowbitPlan(s string) (LowbitPlan, error) {
	p := LowbitPlan{}
	format := func(n string) (*lowbit.Format, error) {
		if n == "mxfp4" {
			return nil, nil
		}
		f, err := lowbit.ByName(n)
		return &f, err
	}
	for _, item := range strings.Split(s, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		layers, fs, ok := strings.Cut(item, ":")
		gs, ds, ok2 := strings.Cut(fs, "/")
		var a, b int
		if _, err := fmt.Sscanf(layers, "%d-%d", &a, &b); err != nil {
			if _, err := fmt.Sscanf(layers, "%d", &a); err != nil {
				ok = false
			}
			b = a
		}
		if !ok || !ok2 || a > b || a < 0 {
			return nil, fmt.Errorf("experts: %q is not FIRST-LAST:GATEUP/DOWN", item)
		}
		g, err := format(gs)
		if err != nil {
			return nil, err
		}
		d, err := format(ds)
		if err != nil {
			return nil, err
		}
		for l := a; l <= b; l++ {
			p[l] = [2]*lowbit.Format{g, d}
		}
	}
	return p, nil
}

func (p LowbitPlan) String() string {
	name := func(f *lowbit.Format) string {
		if f == nil {
			return "mxfp4"
		}
		return f.Name
	}
	var parts []string
	ls := slices.Sorted(maps.Keys(p))
	for i := 0; i < len(ls); {
		j := i
		for j+1 < len(ls) && ls[j+1] == ls[j]+1 && p[ls[j+1]] == p[ls[i]] {
			j++
		}
		parts = append(parts, fmt.Sprintf("%d-%d:%s/%s", ls[i], ls[j], name(p[ls[i]][0]), name(p[ls[i]][1])))
		i = j + 1
	}
	return strings.Join(parts, ",")
}

// WriteLowbitPack writes into dir the pack of rec (as WritePack) with the experts of the layers
// plan names in its formats, encoded from src's floats, each expert's rows weighted by the
// importance of their columns where stats has it (nil: none), a layer at a time as the pack is
// written (a layer's 256 experts of Qwen4-35B-A3B are 0.2 to 0.4 GB). A matrix one of the packs
// of reuse holds in the plan's format is copied from it instead (packs of the same release and
// statistics: for trying plans that mix theirs).
func WriteLowbitPack(rec *HostRecord, sh Shape, src ExpertRows, plan LowbitPlan, stats *Stats, dir string, log io.Writer, reuse ...string) error {
	E, H, I := sh.Experts, sh.Hidden, sh.Inter
	var olds []*safetensors.File
	defer func() {
		for _, f := range olds {
			f.Close()
		}
	}()
	for _, p := range reuse {
		f, err := safetensors.Open(p)
		if err != nil {
			return err
		}
		olds = append(olds, f)
	}
	replace := func(l int, name string) (safetensors.Out, bool, error) {
		n := rec.Layers[l]
		f := plan[l]
		var lf *lowbit.Format
		var rows, cols int
		switch name {
		case n.GateUpScales:
			return safetensors.Out{}, f[0] != nil, nil // in the rows
		case n.DownScales:
			return safetensors.Out{}, f[1] != nil, nil
		case n.GateUpBlocks:
			lf, rows, cols = f[0], rec.Act.GateUpRows(I), H
		case n.DownBlocks:
			lf, rows, cols = f[1], H, I
		}
		if lf == nil {
			return safetensors.Out{}, false, nil
		}
		gateUp := name == n.GateUpBlocks
		rb := lf.RowBytes(cols)
		size := int64(E * rows * rb)
		for _, f := range olds {
			// a pack's matrix of the same format: its plan's (q2i's rows are q2k's size), else
			// one its size tells alone
			op, err := ParseLowbitPlan(f.Metadata["lowbit"])
			if err != nil {
				return safetensors.Out{}, false, err
			}
			of := op[l][1]
			if gateUp {
				of = op[l][0]
			}
			if f.Metadata["lowbit"] == "" {
				if g, err := lowbit.ByRowBytes(cols, rb); err == nil {
					of = &g
				}
			}
			if of == nil || of.Name != lf.Name {
				continue
			}
			if t, ok := f.Lookup(name); ok && slices.Equal(t.Shape, []int{E, rows, rb}) {
				sec, _, err := f.Section(name)
				if err != nil {
					return safetensors.Out{}, false, err
				}
				return safetensors.Out{Name: name, DType: "U8", Shape: t.Shape, Size: size, Data: sec}, true, nil
			}
		}
		var ls *LayerStats
		if stats != nil {
			ls = stats.Layer(l)
		}
		enc := func() ([]byte, error) {
			start := time.Now()
			b := make([]byte, size)
			err := syncx.ForEachAll(context.Background(), runtime.NumCPU(), slices.Collect(func(yield func(int) bool) {
				for e := range E {
					if !yield(e) {
						return
					}
				}
			}), func(_ context.Context, e int) error {
				m := make([]float32, rows*cols)
				var err error
				if gateUp {
					err = src.GateUp(l, e, m)
				} else {
					err = src.Down(l, e, m)
				}
				if err != nil {
					return err
				}
				g, d := ls.Weights(e)
				w := g
				if !gateUp {
					w = d
				}
				for r := range rows {
					lf.Encode(b[(e*rows+r)*rb:(e*rows+r+1)*rb], m[r*cols:(r+1)*cols], w)
				}
				return nil
			})
			if log != nil && err == nil {
				fmt.Fprintf(log, "layer %d: %s in %s (%.0f MB) in %v\n", l, name[strings.LastIndex(name, ".")+1:], lf.Name, float64(size)/1e6, time.Since(start).Round(time.Millisecond))
			}
			return b, err
		}
		return safetensors.Out{Name: name, DType: "U8", Shape: []int{E, rows, rb}, Size: size, Data: &lazy{make: enc}}, true, nil
	}
	meta := map[string]string{"lowbit": plan.String()}
	if stats != nil {
		meta["lowbit_weights"] = "stats"
	}
	return writePack(rec, dir, replace, meta)
}

// lazy reads what make gives when it is first read, and lets it go once read whole.
type lazy struct {
	make func() ([]byte, error)
	r    *bytes.Reader
	done bool
}

func (z *lazy) Read(p []byte) (int, error) {
	if z.done {
		return 0, io.EOF
	}
	if z.r == nil {
		b, err := z.make()
		if err != nil {
			return 0, err
		}
		z.r = bytes.NewReader(b)
	}
	n, err := z.r.Read(p)
	if z.r.Len() == 0 { // (the writer may read no further than the size)
		z.r, z.done = nil, true
	}
	return n, err
}

// MXFP4Rows are the experts of h's MXFP4 layers dequantized (ExpertRows): a pack from another
// pack, rounded twice, for trying plans before encoding from a release.
func MXFP4Rows(h *Host) ExpertRows { return mxfp4Rows{h} }

type mxfp4Rows struct{ h *Host }

func (m mxfp4Rows) rows(l, e int, gateUp bool, dst []float32) error {
	hl := m.h.layers[l]
	if hl == nil || hl.gf != nil || hl.df != nil {
		return fmt.Errorf("experts: layer %d's experts are not MXFP4", l)
	}
	H, I := m.h.shape.Hidden, m.h.shape.Inter
	w, s, rows, cols := hl.gw, hl.ge, m.h.act.GateUpRows(I), H
	if !gateUp {
		w, s, rows, cols = hl.dw, hl.de, H, I
	}
	if len(dst) != rows*cols {
		return fmt.Errorf("experts: %d values for %d x %d", len(dst), rows, cols)
	}
	for r := range rows {
		o := (e*rows + r) * cols
		mxfp4.Dequantize(dst[r*cols:(r+1)*cols], w[o/2:(o+cols)/2], s[o/32:(o+cols)/32])
	}
	return nil
}

func (m mxfp4Rows) GateUp(l, e int, dst []float32) error { return m.rows(l, e, true, dst) }
func (m mxfp4Rows) Down(l, e int, dst []float32) error   { return m.rows(l, e, false, dst) }
