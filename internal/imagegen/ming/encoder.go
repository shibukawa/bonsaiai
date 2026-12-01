package ming

import (
	"context"
	"encoding/json"
	"fmt"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// TextEncoder runs Ling over a prompt's rows and gives the hidden states the image model reads
// (mil.Hidden): ConvertText's programs on the Neural Engine (or the CPU interpreter), each loaded
// for its turn, and the routed experts on the CPU from the derived checkpoint, mapped and not
// wired (experts.Placement.Unwired): a prompt runs nearly every expert of a layer once, and the
// page cache keeps what fits between prompts.
type TextEncoder struct {
	l    Ling
	m    *TextManifest
	dir  string
	dev  *bonsaiai.Device
	w    llm.Weights
	host *experts.Host
	bias map[int][]float32
	// imageBias is the image router's bias by layer; patch the image patch token (config.json's
	// image_patch_token: the start token is it + 1, the end + 2)
	imageBias map[int][]float32
	patch     int
	norm      []float32
	ahead     bool
	log       io.Writer

	// HostExperts runs the routed experts on the CPU in MXFP4 even where the export has their
	// programs for the Neural Engine (TextManifest.ExpertRows): for comparing the two.
	HostExperts bool

	// Times of the last Encode: the programs (loads included) and the experts
	Programs, Experts time.Duration
}

// OpenText opens the text encoder of the export dir (ConvertText) over the derived checkpoint
// (DeriveMXFP4), on dev, or with the CPU interpreter when dev is nil. log, when not nil, shows
// the programs' loads.
func OpenText(dev *bonsaiai.Device, dir, derived string, log io.Writer) (*TextEncoder, error) {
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
	var tok struct {
		Patch int `json:"image_patch_token"`
	}
	if err := json.Unmarshal(raw, &tok); err != nil || tok.Patch == 0 {
		return nil, fmt.Errorf("ming: %s/config.json has no image_patch_token", derived)
	}
	index := filepath.Join(derived, "model.safetensors.index.json")
	w, err := llm.OpenWeights(index, &llm.Arch{Name: "ming"})
	if err != nil {
		return nil, err
	}
	t := &TextEncoder{patch: tok.Patch, l: l, m: m, dir: dir, dev: dev, w: w, bias: map[int][]float32{}, imageBias: map[int][]float32{}, log: log}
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
		if t.imageBias[i], _, err = w.Get(mil.ImageBias(i)); err != nil {
			t.Close()
			return nil, err
		}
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
	n := len(ids)
	if n == 0 {
		return nil, fmt.Errorf("ming: an empty prompt")
	}
	x, err := t.embed(ids, n)
	if err != nil {
		return nil, err
	}
	pos := make([]mil.Position, n)
	for r := range pos {
		pos[r] = mil.Position{r, r, r}
	}
	h, _, err := t.run(ctx, x, pos, nil)
	return h, err
}

// Queries is the rows of the image model's learned queries (Ming's img_gen_scales 16: 16 x 16).
const Queries = mil.CapQueries

// InputImage is an edit's image as Ling reads it: its rows (the vision tower's, Tokens x hidden,
// row by row over a grid of GH x GW merged patches), which take the places of the prompt's patch
// tokens (EditPrompt).
type InputImage struct {
	Rows   []float32
	GH, GW int
}

// Tokens is the image's rows.
func (im *InputImage) Tokens() int { return im.GH * im.GW }

// EncodeImage runs the prompt ids with the image's learned queries after it, as Ming's
// get_condition_embeds_for_image_gen does: the text's rows (with an edit's image, in among them,
// at the patch tokens), the image's start token, the queries' rows (queries, Queries x hidden,
// mlp/'s query_tokens_dict), the end token. Image rows (the edit's and the queries) take 3 D
// positions and the image router. It returns the hidden states mil.Hidden of the text's rows
// (the input image's included) and the last (after the final norm) of the queries' rows, the
// connector's input.
func (t *TextEncoder) EncodeImage(ctx context.Context, ids []int32, queries []float32, img *InputImage) (Hidden, []float32, error) {
	l := t.l
	H := l.Hidden
	n := len(ids)
	if n == 0 || len(queries) != Queries*H {
		return nil, nil, fmt.Errorf("ming: %d text rows, %d values of queries", n, len(queries))
	}
	patch := int32(t.patch)
	all := append(append(append([]int32(nil), ids...), patch+1), make([]int32, Queries)...)
	all = append(all, patch+2)
	x, err := t.embed(all, n+1)
	if err != nil {
		return nil, nil, err
	}
	end, err := t.w.Rows(mil.Embedding, int(patch)+2, int(patch)+3)
	if err != nil {
		return nil, nil, err
	}
	inv := 1 / t.m.Scale
	isImage := make([]bool, len(all))
	// the edit's image rows at its patch tokens
	at := -1
	if img != nil {
		at = slices.Index(ids, patch)
		if at < 0 || at+img.Tokens() > n || slices.ContainsFunc(ids[at:at+img.Tokens()], func(id int32) bool { return id != patch }) || len(img.Rows) != img.Tokens()*H {
			return nil, nil, fmt.Errorf("ming: the prompt holds no %d patch tokens for the image's rows", img.Tokens())
		}
		for j, v := range img.Rows {
			x[at*H+j] = v * inv
		}
		for r := at; r < at+img.Tokens(); r++ {
			isImage[r] = true
		}
	}
	for j, v := range queries {
		x[(n+1)*H+j] = v * inv
	}
	for j, v := range end {
		x[(n+1+Queries)*H+j] = v * inv
	}
	for r := n + 1; r < n+1+Queries; r++ {
		isImage[r] = true
	}
	// get_t_scale_rope_index: text rows count on from the last position; an image's grid of gh x
	// gw takes t = h = w = where the text left off, h and w then plus its row and column less
	// (side - 1) / 2; the text after it goes on from t + 1. The queries are a grid of 1 x Queries
	// (thw 1, 2, 2 Queries merged by 2)
	type grid struct{ at, gh, gw int }
	var grids []grid
	if img != nil {
		grids = append(grids, grid{at, img.GH, img.GW})
	}
	grids = append(grids, grid{n + 1, 1, Queries})
	pos := make([]mil.Position, len(all))
	next, r := 0, 0
	for _, gr := range grids {
		for ; r < gr.at; r++ {
			pos[r] = mil.Position{next, next, next}
			next++
		}
		t0 := next
		for y := range gr.gh {
			for c := range gr.gw {
				pos[r] = mil.Position{t0, t0 + y - (gr.gh-1)/2, t0 + c - (gr.gw-1)/2}
				r++
			}
		}
		next = t0 + 1
	}
	for ; r < len(all); r++ {
		pos[r] = mil.Position{next, next, next}
		next++
	}
	h, last, err := t.run(ctx, x, pos, isImage)
	if err != nil {
		return nil, nil, err
	}
	for k := range h {
		h[k] = h[k][:n*H]
	}
	return h, last[(n+1)*H : (n+1+Queries)*H], nil
}

// embed is the embedding rows of ids[:m] (divided by the scale) in rows of the bucket that
// holds len(ids); zeros past them.
func (t *TextEncoder) embed(ids []int32, m int) ([]float32, error) {
	H := t.l.Hidden
	R, err := t.m.For(len(ids))
	if err != nil {
		return nil, err
	}
	inv := 1 / t.m.Scale
	x := make([]float32, R*H)
	for r, id := range ids[:m] {
		row, err := t.w.Rows(mil.Embedding, int(id), int(id)+1)
		if err != nil {
			return nil, err
		}
		for j, v := range row {
			x[r*H+j] = v * inv
		}
	}
	return x, nil
}

// run runs the parts over x (the bucket's rows, the first len(pos) real, at pos), the rows
// isImage (nil for none) routed by the image router: the hidden states mil.Hidden of the real rows, and
// the last after the final norm.
func (t *TextEncoder) run(ctx context.Context, x []float32, pos []mil.Position, isImage []bool) (Hidden, []float32, error) {
	l := t.l
	H, E, K := l.Hidden, l.Experts, l.TopK
	n := len(pos)
	R := len(x) / H
	t.Programs, t.Experts = 0, 0
	inv := 1 / t.m.Scale
	mask := make([]float32, R*R)
	for q := range R {
		for k := q + 1; k < R; k++ {
			mask[q*R+k] = -1e4
		}
	}
	full := append(append([]mil.Position(nil), pos...), make([]mil.Position, R-n)...)
	for r := n; r < R; r++ {
		full[r] = mil.Position{r, r, r}
	}
	cos, sin := l.Rope(full)
	out := Hidden{}
	want := func(i int) bool { return slices.Contains(t.m.Hidden, i) }
	// with the experts on the Neural Engine, each part is followed by its layer's experts'
	// program at one slot size for the prompt (an expert's rows a call; more go in further calls)
	ne := len(t.m.ExpertRows) > 0 && !t.HostExperts
	slot := 0
	if ne {
		slot = t.m.ExpertRows[len(t.m.ExpertRows)-1]
		for _, r := range t.m.ExpertRows {
			if n*K <= r*E*3/4 {
				slot = r
				break
			}
		}
	}
	var names []string
	for _, p := range t.m.Parts {
		names = append(names, t.m.Program(p, R))
		if ne {
			names = append(names, p.Experts+"#"+RowsFunction(slot))
		}
	}
	xs, idx, w, ys := make([][]float32, n), make([][]int, n), make([][]float32, n), make([][]float32, n)
	for r := range n {
		idx[r], w[r], ys[r] = make([]int, K), make([]float32, K), make([]float32, H)
	}
	t0 := time.Now()
	var expertsTime time.Duration
	var y []float32 // the part's output, the next experts' program's rows
	W := l.PartOut()
	err := runner.InTurn(ctx, names, t.ahead, t.open, func(i int, p runner.Program) error {
		part := i
		if ne {
			part = i / 2
		}
		layer := t.m.Parts[part].Layer
		if !ne || i%2 == 0 {
			var err error
			if y, err = p.Run(ctx, map[string][]float32{"x": x, "mask": mask, "cos": cos, "sin": sin}); err != nil {
				return err
			}
			for r := range n {
				row := y[r*W : (r+1)*W]
				xs[r] = row[H : 2*H]
				if isImage != nil && isImage[r] {
					l.Choose(row[2*H+E:2*H+2*E], t.imageBias[layer], idx[r], w[r])
				} else {
					l.Choose(row[2*H:2*H+E], t.bias[layer], idx[r], w[r])
				}
				clear(ys[r])
			}
			if ne {
				return nil // the experts' program next
			}
		}
		te := time.Now()
		if ne {
			if err := runExperts(ctx, p, slot, l, xs, idx, w, ys); err != nil {
				return err
			}
		} else if err := t.host.Run(layer, xs, idx, w, ys); err != nil {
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
		return nil, nil, err
	}
	last := scaled(x[:n*H], t.m.Scale)
	for r := range n {
		rmsNorm(last[r*H:(r+1)*H], t.norm, l.Eps)
	}
	if want(l.Layers) {
		out[l.Layers] = last
	}
	t.Experts = expertsTime
	t.Programs = time.Since(t0) - expertsTime
	return out, last, nil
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

// runExperts runs a layer's routed experts with their program on the Neural Engine (mil.ExpertsPart
// of slot rows an expert): each row's chosen experts get the row in a slot of theirs, a call at a
// time while some expert has rows left; each output row is added to its row's ys, weighed by w.
func runExperts(ctx context.Context, p runner.Program, slot int, l Ling, xs [][]float32, idx [][]int, w [][]float32, ys [][]float32) error {
	E, H := l.Experts, l.Hidden
	type at struct{ r, k int }
	by := make([][]at, E)
	most := 0
	for r, ix := range idx {
		for k, e := range ix {
			by[e] = append(by[e], at{r, k})
			most = max(most, len(by[e]))
		}
	}
	x := make([]float32, E*slot*H)
	for pass := 0; pass*slot < most; pass++ {
		clear(x)
		for e, list := range by {
			for j := pass * slot; j < min(len(list), (pass+1)*slot); j++ {
				copy(x[(e*slot+j-pass*slot)*H:], xs[list[j].r])
			}
		}
		y, err := p.Run(ctx, map[string][]float32{"x": x})
		if err != nil {
			return err
		}
		for e, list := range by {
			for j := pass * slot; j < min(len(list), (pass+1)*slot); j++ {
				a := list[j]
				o := y[(e*slot+j-pass*slot)*H:][:H]
				f32.Axpy(ys[a.r], w[a.r][a.k], o)
			}
		}
	}
	return nil
}
