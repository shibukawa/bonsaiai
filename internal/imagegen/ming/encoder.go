package ming

import (
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/shibukawa/hwnpu"
	"github.com/shibukawa/hwnpu/internal/console"
	"github.com/shibukawa/hwnpu/internal/imagegen/ming/mil"
	"github.com/shibukawa/hwnpu/internal/llm"
	"github.com/shibukawa/hwnpu/internal/llm/experts"
	"github.com/shibukawa/hwnpu/internal/llm/runner"
)

// TextEncoder runs Ling over a prompt's rows and gives the hidden states the image model reads
// (mil.Hidden): ConvertText's programs on the Neural Engine (or the CPU interpreter), each loaded
// for its turn, and the routed experts on the CPU from the derived checkpoint, mapped and not
// wired (experts.Placement.Unwired): a prompt runs nearly every expert of a layer once, and the
// page cache keeps what fits between prompts.
type TextEncoder struct {
	l     Ling
	m     *TextManifest
	dir   string
	dev   *hwnpu.Device
	w     llm.Weights
	host  *experts.Host
	bias  map[int][]float32
	norm  []float32
	ahead bool
	log   io.Writer

	// Times of the last Encode: the programs (loads included) and the experts
	Programs, Experts time.Duration
}

// OpenText opens the text encoder of the export dir (ConvertText) over the derived checkpoint
// (DeriveMXFP4), on dev, or with the CPU interpreter when dev is nil. log, when not nil, shows
// the programs' loads.
func OpenText(dev *hwnpu.Device, dir, derived string, log io.Writer) (*TextEncoder, error) {
	m, err := ReadTextManifest(dir)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(derived, "config.json"))
	if err != nil {
		return nil, err
	}
	l, err := mil.ParseLing(raw)
	if err != nil {
		return nil, err
	}
	index := filepath.Join(derived, "model.safetensors.index.json")
	w, err := llm.OpenWeights(index, &llm.Arch{Name: "ming"})
	if err != nil {
		return nil, err
	}
	t := &TextEncoder{l: l, m: m, dir: dir, dev: dev, w: w, bias: map[int][]float32{}, log: log}
	if dev != nil {
		t.ahead = runner.Ahead(dev)
	}
	rec := &experts.HostRecord{Checkpoint: index, Layers: map[int]experts.MXFP4{}, Act: experts.Act{Kind: experts.ActSiLU}}
	for i := l.Dense; i < l.Layers; i++ {
		rec.Layers[i] = mil.ExpertsNames(i)
		b, _, err := w.Get(mil.ExpertBias(i))
		if err != nil {
			t.Close()
			return nil, err
		}
		t.bias[i] = b
	}
	if t.norm, _, err = w.Get(mil.FinalNorm); err != nil {
		t.Close()
		return nil, err
	}
	if t.host, err = experts.OpenHostWith(rec, l.Shape(), experts.Placement{Unwired: true}); err != nil {
		t.Close()
		return nil, err
	}
	return t, nil
}

// Close closes the experts and the checkpoint.
func (t *TextEncoder) Close() error {
	if t.host != nil {
		t.host.Close()
		t.host = nil
	}
	if t.w != nil {
		err := t.w.Close()
		t.w = nil
		return err
	}
	return nil
}

// Hidden is the hidden states of a prompt: by the hidden state's number (mil.Hidden), its rows
// (tokens x hidden, float32).
type Hidden map[int][]float32

// Encode runs the prompt ids and returns its hidden states mil.Hidden of its rows.
func (t *TextEncoder) Encode(ctx context.Context, ids []int32) (Hidden, error) {
	l := t.l
	H, E, K := l.Hidden, l.Experts, l.TopK
	n := len(ids)
	if n == 0 {
		return nil, fmt.Errorf("ming: an empty prompt")
	}
	R, err := t.m.For(n)
	if err != nil {
		return nil, err
	}
	t.Programs, t.Experts = 0, 0
	inv := 1 / t.m.Scale
	x := make([]float32, R*H) // the hidden state entering the part, divided by the scale; zeros past the prompt
	for r, id := range ids {
		row, err := t.w.Rows(mil.Embedding, int(id), int(id)+1)
		if err != nil {
			return nil, err
		}
		for j, v := range row {
			x[r*H+j] = v * inv
		}
	}
	mask := make([]float32, R*R)
	for q := range R {
		for k := q + 1; k < R; k++ {
			mask[q*R+k] = -1e4
		}
	}
	out := Hidden{}
	want := func(i int) bool { return slices.Contains(t.m.Hidden, i) }
	names := make([]string, len(t.m.Parts))
	for i, p := range t.m.Parts {
		names[i] = t.m.Program(p, R)
	}
	xs, idx, w, ys := make([][]float32, n), make([][]int, n), make([][]float32, n), make([][]float32, n)
	for r := range n {
		idx[r], w[r], ys[r] = make([]int, K), make([]float32, K), make([]float32, H)
	}
	t0 := time.Now()
	var expertsTime time.Duration
	err = runner.InTurn(ctx, names, t.ahead, t.open, func(i int, p runner.Program) error {
		layer := t.m.Parts[i].Layer
		y, err := p.Run(ctx, map[string][]float32{"x": x, "mask": mask})
		if err != nil {
			return err
		}
		te := time.Now()
		W := l.PartOut()
		for r := range n {
			row := y[r*W : (r+1)*W]
			xs[r] = row[H : 2*H]
			l.Choose(row[2*H:2*H+E], t.bias[layer], idx[r], w[r])
			clear(ys[r])
		}
		if err := t.host.Run(layer, xs, idx, w, ys); err != nil {
			return err
		}
		next := make([]float32, R*H)
		for r := range n {
			row := y[r*W : r*W+H]
			for j := range H {
				next[r*H+j] = row[j] + ys[r][j]*inv
			}
		}
		x = next
		if i := layer + 1; want(i) && i < l.Layers {
			out[i] = scaled(x[:n*H], t.m.Scale)
		}
		expertsTime += time.Since(te)
		return nil
	})
	if err != nil {
		return nil, err
	}
	if want(l.Layers) {
		h := scaled(x[:n*H], t.m.Scale)
		for r := range n {
			rmsNorm(h[r*H:(r+1)*H], t.norm, l.Eps)
		}
		out[l.Layers] = h
	}
	t.Experts = expertsTime
	t.Programs = time.Since(t0) - expertsTime
	return out, nil
}

// open loads a part's function, on the device unless it is nil, and fails unless it runs on the
// NPU alone.
func (t *TextEncoder) open(ctx context.Context, name string) (runner.Program, error) {
	path := filepath.Join(t.dir, name)
	var bar *console.Bar
	if t.log != nil {
		bar = console.NewLoadBar(t.log, "  loading "+name, llm.PartBytes(path))
	}
	p, err := runner.Open(ctx, t.dev, path)
	if err == nil && t.dev != nil && !p.OnNPU() {
		p.Close()
		p, err = nil, fmt.Errorf("%s does not run on the NPU alone", name)
	}
	if bar != nil {
		if err != nil {
			bar.Failed("failed")
		} else {
			bar.Done(console.Duration(bar.Elapsed()))
		}
	}
	return p, err
}

// scaled is a copy of x times s.
func scaled(x []float32, s float32) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * s
	}
	return out
}

// rmsNorm is BailingMoeV2RMSNorm of x in place, in float32.
func rmsNorm(x, w []float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	r := float32(1 / math.Sqrt(ss/float64(len(x))+eps))
	for i := range x {
		x[i] = x[i] * r * w[i]
	}
}
