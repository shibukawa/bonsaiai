package flux2klein

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// This file runs Qwen3's layers, context_embedder and the DiT on ggml's graphs BonsaiAI builds
// (internal/llm/ggmldec, the HTP through ggml's Hexagon backend) in place of the export's
// programs of them; the VAE stays the export's (QNN's) programs. The Core AI and QNN versions do
// not hash it (model-recipes.yaml).

// GGMLFile is the text encoder's and the DiT's file in a ggml-hexagon package
// (ggmldec.WriteFlux2GGUF's).
const GGMLFile = "model.gguf"

// QNNExportHere is the directory of s's export for the Hexagon NPU converted here already
// (PrepareQNN's), "" when it is not.
func QNNExportHere(s QNNSetup) string {
	o := s.QNNOptions
	o.Only = nil
	if err := o.FromQualcommRecipe(s.Name); err != nil {
		return ""
	}
	out := filepath.Join(s.Dir, QNNExportName(s.Name, o))
	if llm.ExportDone(out + ".done") {
		return out
	}
	return ""
}

// OpenGGML is OpenAt with the text encoder and the DiT of the ggml-hexagon package in dir on
// ggml's graphs, the export's (QNN's) programs for the VAE: those are each loaded once and held
// (the export's own loader drops one stage as it loads the other, as its DiT did not fit beside
// them).
func OpenGGML(ctx context.Context, dev *bonsaiai.Device, export, dir string, w, h int, log io.Writer) (*Pipeline, error) {
	p, err := OpenAt(ctx, dev, export, w, h, log)
	if err != nil {
		return nil, err
	}
	if p.prog == nil {
		p.Close()
		return nil, errors.New("flux2klein: ggml's graphs take an export of Convert, not of IRON")
	}
	g, err := openGGML(ctx, filepath.Join(dir, GGMLFile), p.prog)
	if err != nil {
		p.Close()
		return nil, err
	}
	e := p.prog
	inner, release := e.loader, e.release
	e.loader = func(ctx context.Context, name string) (runner.Program, error) {
		if prog := g.program(name); prog != nil {
			return prog, nil
		}
		if strings.HasPrefix(filepath.Base(name), "vae_") {
			return g.held(ctx, name)
		}
		if inner != nil {
			return inner(ctx, name)
		}
		return runner.Open(ctx, e.dev, e.path(name))
	}
	e.release = func() error {
		err := g.close()
		if release != nil {
			err = errors.Join(err, release())
		}
		return err
	}
	if devenv.Value("ggml.trace") != "" {
		g.m.Trace = p.logf
	}
	p.logf("the text encoder and the DiT on ggml's graphs (%s)", g.device)
	return p, nil
}

// ggmlModel is the text encoder and the DiT on ggml's graphs, and the export's programs of the
// VAE held.
type ggmlModel struct {
	m      *ggmldec.Flux2
	l      *ggml.Lib
	be     ggml.Backend
	device string
	e      *progEngine
	groups map[string]ggmlGroup // the programs' names it takes
	mu     sync.Mutex
	vae    map[string]runner.Program
	// pending are the inputs of the steps whose first group ran, in order (a picture each)
	pending []ggmlStep
}

// ggmlStep is a step's inputs of its first group: the patches, the text's rows (divided by
// mil.DitScale, as ggmldec.Flux2 takes them) and the double blocks' modulation rows.
type ggmlStep struct{ x, ctx, mods []float32 }

// ggmlGroup is a program of the export ggml's graphs take the place of.
type ggmlGroup struct {
	kind         string // text, ctx, double, single
	first, count int
	last         bool // the last group of the single blocks (the velocity out)
}

func openGGML(ctx context.Context, path string, e *progEngine) (*ggmlModel, error) {
	name := devenv.Value("ggml.device")
	if name == "" {
		name = "HTP0"
	}
	if name != "CPU" {
		if err := llm.LockNPU(ctx); err != nil {
			return nil, err
		}
	}
	l, err := ggml.Load("")
	if err != nil {
		return nil, err
	}
	dv, err := l.DeviceByName(name)
	if err != nil {
		return nil, err
	}
	be, err := l.Open(dv)
	if err != nil {
		return nil, err
	}
	m, err := ggmldec.OpenFlux2(l, be, path)
	if err != nil {
		l.Close(be)
		return nil, err
	}
	if c := e.m.Dit; m.Cfg.Hidden != c.Hidden || m.Cfg.HeadDim != c.HeadDim || m.Cfg.Doubles != c.Doubles || m.Cfg.Singles != c.Singles {
		m.Close()
		l.Close(be)
		return nil, fmt.Errorf("flux2klein: %s is not the export's DiT (%d of %d, %d and %d blocks)", path, m.Cfg.Hidden, m.Cfg.HeadDim, m.Cfg.Doubles, m.Cfg.Singles)
	}
	g := &ggmlModel{m: m, l: l, be: be, device: name, e: e, groups: map[string]ggmlGroup{}, vae: map[string]runner.Program{}}
	tg := e.m.TextGroups
	for i, t := range tg {
		var first int
		if _, err := fmt.Sscanf(strings.TrimSuffix(filepath.Base(t.Name), filepath.Ext(t.Name)), "text_%d", &first); err != nil {
			g.close()
			return nil, fmt.Errorf("flux2klein: the text group %s", t.Name)
		}
		end := mil.TextTaps[len(mil.TextTaps)-1]
		if i+1 < len(tg) {
			fmt.Sscanf(strings.TrimSuffix(filepath.Base(tg[i+1].Name), filepath.Ext(tg[i+1].Name)), "text_%d", &end)
		}
		g.groups[t.Name] = ggmlGroup{kind: "text", first: first, count: end - first}
	}
	g.groups[e.m.Ctx] = ggmlGroup{kind: "ctx"}
	steps := [][2][]Group{{e.m.Doubles, e.m.Singles}}
	for _, s := range e.m.Sizes {
		steps = append(steps, [2][]Group{s.Doubles, s.Singles})
	}
	if e.edit != nil {
		for _, st := range e.edit.Steps {
			steps = append(steps, [2][]Group{st.Doubles, st.Singles})
		}
	}
	for _, s := range steps {
		for _, d := range s[0] {
			g.groups[d.Name] = ggmlGroup{kind: "double", first: d.First, count: d.Count}
		}
		for _, d := range s[1] {
			g.groups[d.Name] = ggmlGroup{kind: "single", first: d.First, count: d.Count, last: d.First+d.Count == e.m.Dit.Singles}
		}
	}
	return g, nil
}

// program is the program on ggml's graphs of the export's program name, nil for one they do not
// take (the VAE's).
func (g *ggmlModel) program(name string) runner.Program {
	gr, ok := g.groups[name]
	if !ok {
		return nil
	}
	return &ggmlProgram{g: g, gr: gr}
}

// held is the export's program name, loaded once and held until the pipeline is closed.
func (g *ggmlModel) held(ctx context.Context, name string) (runner.Program, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if p, ok := g.vae[name]; ok {
		return heldProgram{p}, nil
	}
	e := g.e
	p, err := runner.Open(ctx, e.dev, e.path(name))
	if err != nil {
		return nil, err
	}
	if e.dev != nil && !p.OnNPU() {
		p.Close()
		return nil, fmt.Errorf("%s does not run on the NPU alone", filepath.Base(name))
	}
	g.vae[name] = p
	return heldProgram{p}, nil
}

func (g *ggmlModel) close() error {
	g.mu.Lock()
	defer g.mu.Unlock()
	var err error
	for _, p := range g.vae {
		err = errors.Join(err, p.Close())
	}
	g.vae = map[string]runner.Program{}
	if g.m != nil {
		g.m.Close()
		g.l.Close(g.be)
		g.m = nil
	}
	return err
}

// ggmlProgram is a program of the export run on ggml's graphs, with its inputs and output as the
// export's: the residual streams divided by mil.TextScale and mil.DitScale.
type ggmlProgram struct {
	g  *ggmlModel
	gr ggmlGroup
}

func (p *ggmlProgram) Inputs() map[string][]int    { return nil }
func (p *ggmlProgram) Output() []int               { return nil }
func (p *ggmlProgram) Metadata() map[string]string { return nil }
func (p *ggmlProgram) OnNPU() bool                 { return true }
func (p *ggmlProgram) Close() error                { return nil }

func (p *ggmlProgram) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	g := p.g
	m := g.m
	if m == nil {
		return nil, errors.New("flux2klein: ggml's graphs are closed")
	}
	switch p.gr.kind {
	case "text":
		return m.Text(p.gr.first, p.gr.count, in["x"], in["kbias"])
	case "ctx":
		return m.Ctx(in["x"])
	}
	// a step of the DiT runs whole on the last group (one graph, Flux2.Step): the first group's
	// inputs wait for it, the groups between pass their input on
	switch {
	case p.gr.kind == "double" && p.gr.first == 0:
		g.mu.Lock()
		g.pending = append(g.pending, ggmlStep{x: in["x"], ctx: in["ctx"], mods: append([]float32(nil), in["mods"]...)})
		g.mu.Unlock()
		return in["x"], nil
	case !p.gr.last:
		return in["x"], nil
	}
	g.mu.Lock()
	if len(g.pending) == 0 {
		g.mu.Unlock()
		return nil, errors.New("flux2klein: the DiT's last group ran before its first")
	}
	st := g.pending[0]
	g.pending = g.pending[1:]
	g.mu.Unlock()
	c := g.e.m.Dit
	E := c.Hidden
	rows, err := ditRows(in["cos"], in["sin"], c)
	if err != nil {
		return nil, err
	}
	mods := append(st.mods, in["mods"]...) // the double blocks' 12 rows, the single blocks' 3 and norm_out's 2
	if len(mods) != ggmldec.Flux2ModRows*E {
		return nil, fmt.Errorf("flux2klein: %d modulation rows for the DiT's %d", len(mods)/E, ggmldec.Flux2ModRows)
	}
	for _, r := range []int{1, 4, 7, 10, 13, 15} { // the scales, 1 + scale
		for i := r * E; i < (r+1)*E; i++ {
			mods[i]++
		}
	}
	return m.Step(rows, st.x, st.ctx, mods, c.Tokens())
}

// ditRows are the rows of the DiT's call whose rotary tables are cos and sin (mil.RopeValues'
// over the image stream's rows, then the text's): each row's positions, told by each axis's
// lowest frequency (its angle is a position times it, under 1 radian for any of the rows).
func ditRows(cos, sin []float32, c Config) (ggmldec.Flux2Rows, error) {
	D := c.HeadDim
	if len(cos) == 0 || len(cos)%D != 0 || len(sin) != len(cos) || len(c.Axes) != 4 {
		return ggmldec.Flux2Rows{}, fmt.Errorf("flux2klein: rotary tables of %d and %d values for heads of %d", len(cos), len(sin), D)
	}
	n := len(cos) / D
	r := ggmldec.Flux2Rows{Image: n - c.TextRows, Text: c.TextRows, Pos: make([][4]int32, n)}
	if r.Image <= 0 {
		return r, fmt.Errorf("flux2klein: %d rows for %d of text", n, c.TextRows)
	}
	at := 0
	for a, dim := range c.Axes {
		k := dim/2 - 1
		f := 1 / math.Pow(c.Theta, float64(2*k)/float64(dim))
		i := at + k
		for row := range n {
			ang := math.Atan2(float64(sin[row*D+i]), float64(cos[row*D+i]))
			r.Pos[row][a] = int32(math.Round(ang / f))
		}
		at += dim / 2
	}
	return r, nil
}
