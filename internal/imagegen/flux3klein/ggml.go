package flux3klein

import (
	"context"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// This file runs Qwen3-VL's layers, context_embedder and the DiT on ggml's graphs BonsaiAI builds
// (internal/llm/ggmldec, the HTP through ggml's Hexagon backend) in place of the export's programs
// of them; the VAE stays the export's (QNN's) programs, held. The Core AI and QNN versions do not
// hash it (model-recipes.yaml).

// GGMLFile is the text encoder's and the DiT's file in a ggml-hexagon package
// (ggmldec.WriteFlux3GGUF's).
const GGMLFile = "model.gguf"

// OpenGGML is Open with the text encoder and the DiT of the ggml-hexagon package in dir on ggml's
// graphs, the export's programs for the VAE.
func OpenGGML(ctx context.Context, dev *bonsaiai.Device, export, dir string, w, h int, log io.Writer) (*Pipeline, error) {
	p, err := Open(ctx, dev, export, w, h, log)
	if err != nil {
		return nil, err
	}
	if p.m == nil {
		p.Close()
		return nil, errors.New("flux3klein: ggml's graphs take an export of Convert, not of IRON")
	}
	g, err := openGGML(ctx, filepath.Join(dir, GGMLFile), p)
	if err != nil {
		p.Close()
		return nil, err
	}
	inner, release := p.loader, p.release
	p.loader = func(ctx context.Context, name string) (runner.Program, error) {
		if prog := g.program(name); prog != nil {
			return prog, nil
		}
		if strings.HasPrefix(filepath.Base(name), "vae_") {
			return g.held(ctx, name)
		}
		if inner != nil {
			return inner(ctx, name)
		}
		return runner.Open(ctx, p.dev, filepath.Join(p.dir, name))
	}
	p.release = func() error {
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

// ggmlModel is the text encoder and the DiT on ggml's graphs, and the export's programs of the VAE
// held.
type ggmlModel struct {
	m      *ggmldec.Flux3
	l      *ggml.Lib
	be     ggml.Backend
	device string
	p      *Pipeline
	groups map[string]ggmlGroup
	mu     sync.Mutex
	vae    map[string]runner.Program
	// pending are the steps whose mode blocks ran, in order: the last group of single blocks runs
	// each whole (Flux3.Step)
	pending []ggmlStep
	text    *ggmlStep // the text's mode blocks' inputs, waiting for the image's
}

// ggmlStep is a step's inputs of its mode blocks: the text's stream, the patches, their
// modulation rows.
type ggmlStep struct{ txt, patches, textMods, imageMods []float32 }

// ggmlGroup is a program of the export ggml's graphs take the place of.
type ggmlGroup struct {
	kind         string // text, ctx, textModes, imageModes, single
	first, count int
	last         bool
}

func openGGML(ctx context.Context, path string, p *Pipeline) (*ggmlModel, error) {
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
	m, err := ggmldec.OpenFlux3(l, be, path)
	if err != nil {
		l.Close(be)
		return nil, err
	}
	if c := p.m.Dit; m.Cfg.Hidden != c.Hidden || m.Cfg.HeadDim != c.HeadDim || m.Cfg.Modes != c.Modes || m.Cfg.Singles != c.Singles {
		m.Close()
		l.Close(be)
		return nil, fmt.Errorf("flux3klein: %s is not the export's DiT", path)
	}
	g := &ggmlModel{m: m, l: l, be: be, device: name, p: p, groups: map[string]ggmlGroup{}, vae: map[string]runner.Program{}}
	last := mil.TextTaps[len(mil.TextTaps)-1]
	for _, v := range p.m.Variants {
		for i, t := range v.TextGroups {
			var first int
			if _, err := fmt.Sscanf(strings.TrimSuffix(filepath.Base(t.Name), filepath.Ext(t.Name)), "text_%d", &first); err != nil {
				g.close()
				return nil, fmt.Errorf("flux3klein: the text group %s", t.Name)
			}
			end := last
			if i+1 < len(v.TextGroups) {
				fmt.Sscanf(strings.TrimSuffix(filepath.Base(v.TextGroups[i+1].Name), filepath.Ext(v.TextGroups[i+1].Name)), "text_%d", &end)
			}
			g.groups[t.Name] = ggmlGroup{kind: "text", first: first, count: end - first}
		}
		g.groups[v.Ctx] = ggmlGroup{kind: "ctx"}
		g.groups[v.TextModes] = ggmlGroup{kind: "textModes"}
		g.groups[v.ImageModes] = ggmlGroup{kind: "imageModes"}
		for _, s := range v.Singles {
			g.groups[s.Name] = ggmlGroup{kind: "single", first: s.First, count: s.Count, last: s.First+s.Count == p.m.Dit.Singles}
		}
	}
	return g, nil
}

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
	if pr, ok := g.vae[name]; ok {
		return heldProgram{pr}, nil
	}
	p := g.p
	pr, err := runner.Open(ctx, p.dev, filepath.Join(p.dir, name))
	if err != nil {
		return nil, err
	}
	if p.dev != nil && !pr.OnNPU() {
		pr.Close()
		return nil, fmt.Errorf("%s does not run on the NPU alone", filepath.Base(name))
	}
	g.vae[name] = pr
	return heldProgram{pr}, nil
}

func (g *ggmlModel) close() error {
	g.mu.Lock()
	defer g.mu.Unlock()
	var err error
	for _, pr := range g.vae {
		err = errors.Join(err, pr.Close())
	}
	g.vae = map[string]runner.Program{}
	if g.m != nil {
		g.m.Close()
		g.l.Close(g.be)
		g.m = nil
	}
	return err
}

// ggmlProgram is a program of the export run on ggml's graphs, its inputs and output as the
// export's: the residual streams divided by mil's TextScale, TextStreamScale and DitScale (as
// ggmldec.Flux3 holds them).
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
		return nil, errors.New("flux3klein: ggml's graphs are closed")
	}
	E := m.Cfg.Hidden
	switch p.gr.kind {
	case "text":
		return m.Text(p.gr.first, p.gr.count, in["x"], in["kbias"])
	case "ctx":
		return m.Ctx(in["x0"], in["x1"])
	case "textModes":
		// the step runs whole on the last single group: the streams' shapes are given back
		g.mu.Lock()
		g.text = &ggmlStep{txt: in["x"], textMods: append([]float32(nil), in["mods"]...)}
		g.mu.Unlock()
		return make([]float32, len(in["x"])), nil
	case "imageModes":
		g.mu.Lock()
		st := g.text
		g.text = nil
		if st == nil {
			g.mu.Unlock()
			return nil, errors.New("flux3klein: the image's mode blocks ran before the text's")
		}
		st.patches, st.imageMods = in["x"], append([]float32(nil), in["mods"]...)
		g.pending = append(g.pending, *st)
		g.mu.Unlock()
		return make([]float32, len(in["x"])/m.Cfg.Latent*E), nil
	}
	if !p.gr.last {
		return in["x"], nil
	}
	g.mu.Lock()
	if len(g.pending) == 0 {
		g.mu.Unlock()
		return nil, errors.New("flux3klein: the DiT's last group ran before its mode blocks")
	}
	st := g.pending[0]
	g.pending = g.pending[1:]
	g.mu.Unlock()
	mods := append(append(append([]float32(nil), st.textMods...), st.imageMods...), in["mods"]...)
	if len(mods) != ggmldec.Flux3ModRows*E {
		return nil, fmt.Errorf("flux3klein: %d modulation rows for the DiT's %d", len(mods)/E, ggmldec.Flux3ModRows)
	}
	for _, r := range []int{mil.ModTextEarly + 1, mil.ModImageEarly + 1, mil.ModTextSingle + 1, mil.ModImageSingle + 1, mil.ModOut} {
		for i := r * E; i < (r+1)*E; i++ {
			mods[i]++
		}
	}
	return m.Step(g.p.H/16, g.p.W/16, st.txt, st.patches, mods)
}
