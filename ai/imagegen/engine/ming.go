package engine

import (
	"context"
	"errors"
	"fmt"
	"image"
	"path/filepath"
	"time"

	"github.com/shibukawa/hwnpu/ai/imagegen"
	"github.com/shibukawa/hwnpu/internal/airole"
	"github.com/shibukawa/hwnpu/internal/chat"
	"github.com/shibukawa/hwnpu/internal/imagegen/aspect"
	"github.com/shibukawa/hwnpu/internal/imagegen/flux2klein"
	"github.com/shibukawa/hwnpu/internal/imagegen/ming"
	"github.com/shibukawa/hwnpu/internal/llm/iron"
)

// Ming-Image: 12 steps (the last from sigma 0 to 0, left out) without guidance, a prompt after
// another, from a prompt alone, on AMD's NPU: the export of tools/amd/iron_ming_dit.py of every size
// of models.yaml's npu.amd (its text encoder in text/).

func prepareMing(e airole.PrepareEnv) (f airole.Files, err error) {
	m, base := e.Model, e.Base
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		f.Set("export", dir)
		return f, nil
	}
	if !e.NPU.AMD() {
		return f, fmt.Errorf("ai/imagegen: %s runs on AMD's NPU alone for now", m.Name)
	}
	as, err := flux2klein.NPUAspects(m, "amd", flux2klein.NPUGeneration("amd"))
	if err != nil {
		return f, err
	}
	dir, err := ming.PrepareAMD(chat.WithModel(e.Ctx, base), base, aspect.SizesOf(as), as[0].Width, as[0].Height, e.Log)
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	return f, nil
}

// mingFam draws with Ming-Image.
type mingFam struct {
	g   *generator
	dir string
	p   *ming.Pipeline
	at  image.Point
}

func loadMing(ctx context.Context, g *generator, f airole.Files, e airole.LoadEnv) (family, error) {
	x := &mingFam{g: g, dir: f.Path("export")}
	if !ming.IsIronExport(x.dir) {
		return nil, fmt.Errorf("ai/imagegen: %s is no export of tools/amd/%s with its text encoder", x.dir, ming.AMDTool)
	}
	g.amd = true
	g.parse = func(spec string) (int, int, error) { return aspect.ParseOrSide(spec, 16) }
	g.sizes = points(ming.Sizes(x.dir))
	if len(g.sizes) == 0 {
		return nil, fmt.Errorf("ai/imagegen: the export %s draws no size", x.dir)
	}
	var err error
	if g.dev, err = openAMD(ctx); err != nil {
		return nil, err
	}
	iron.ShareExport(x.dir, logfOf(e.Log))
	if _, err := x.open(ctx, g.sizes[0]); err != nil {
		return nil, err
	}
	return x, nil
}

func (x *mingFam) open(ctx context.Context, size image.Point) (*ming.Pipeline, error) {
	if x.p != nil && x.at == size {
		return x.p, nil
	}
	if x.p != nil {
		x.p.Close()
		x.p = nil
	}
	t0 := time.Now()
	p, err := ming.Open(ctx, x.g.dev, x.dir, size.X, size.Y, x.g.log)
	if err != nil {
		return nil, err
	}
	p.Logf = logfOf(x.g.log)
	x.g.logf("loaded %s (%dx%d) in %.1f s", filepath.Base(x.dir), size.X, size.Y, time.Since(t0).Seconds())
	x.p, x.at = p, size
	return p, nil
}

func (x *mingFam) warm(ctx context.Context, r *run) error {
	p, err := x.open(ctx, r.size)
	if err != nil {
		return err
	}
	return x.drawSteps(ctx, r, p.Sigmas()[:2])
}

func (x *mingFam) draw(ctx context.Context, r *run) error {
	o := r.o
	if o.Negative != "" || o.Guidance > 1 {
		return errors.New("Ming-Image draws without classifier-free guidance (Negative, Guidance)")
	}
	if len(o.References) > 0 {
		return errors.New("ai/imagegen: Ming-Image's edits are not supported yet (text to image only)")
	}
	p, err := x.open(ctx, r.size)
	if err != nil {
		return err
	}
	sig := p.Sigmas()
	if o.Steps != 0 && o.Steps != len(sig)-1 {
		return fmt.Errorf("Ming-Image's export draws in %d steps (Steps)", len(sig)-1)
	}
	return x.drawSteps(ctx, r, sig)
}

// drawSteps draws r's pictures over sig, a prompt after another.
func (x *mingFam) drawSteps(ctx context.Context, r *run, sig []float64) error {
	if x.p == nil || x.at != r.size {
		r.phase(imagegen.PhaseOpen)
	}
	t0 := time.Now()
	p, err := x.open(ctx, r.size)
	if err != nil {
		return err
	}
	r.opened(t0)
	for i, prompt := range r.prompts {
		r.phase(imagegen.PhasePrompt)
		t := time.Now()
		cond, err := p.Encode(ctx, prompt)
		if err != nil {
			return err
		}
		r.out.Prompts += time.Since(t)
		xs := r.batch(i, i+1, len(sig)-1, p.Noise)
		lat, err := p.Generate(ctx, cond, xs[0], sig, ming.StepFunc(r.stepsOf(sig)))
		if err != nil {
			return err
		}
		r.latents(i, lat)
		r.phase(imagegen.PhaseDecode)
		t = time.Now()
		img, err := p.Decode(ctx, lat, r.stage)
		if err != nil {
			return err
		}
		if err := r.drawn(i, time.Since(t), img); err != nil {
			return err
		}
	}
	return nil
}

func (x *mingFam) close() error {
	if x.p == nil {
		return nil
	}
	err := x.p.Close()
	x.p = nil
	return err
}
