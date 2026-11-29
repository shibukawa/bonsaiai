package engine

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"time"

	"github.com/shibukawa/hwnpu/ai/imagegen"
	"github.com/shibukawa/hwnpu/internal/airole"
	"github.com/shibukawa/hwnpu/internal/chat"
	"github.com/shibukawa/hwnpu/internal/imagegen/aspect"
	"github.com/shibukawa/hwnpu/internal/imagegen/flux2klein"
	"github.com/shibukawa/hwnpu/internal/imagegen/ming"
	"github.com/shibukawa/hwnpu/internal/llm"
)

// Ming-Image: Ling (a 16B mixture of experts, its experts on the CPU in MXFP4) reads the prompt and
// the learned queries, a connector and a Z-Image DiT draw, 12 steps without guidance, on Apple's
// Neural Engine alone (internal/imagegen/ming): a Core AI export converted from the checkpoint.

func prepareMing(e airole.PrepareEnv) (f airole.Files, err error) {
	m, base := e.Model, e.Base
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		f.Set("export", dir)
		return f, nil
	}
	if e.NPU.Format != llm.BackendCoreAI {
		return f, fmt.Errorf("ai/imagegen: %s runs on Apple's Neural Engine alone; not yet on %s", m.Name, e.NPU.Format)
	}
	ctx := chat.WithModel(e.Ctx, base)
	as, err := flux2klein.NPUAspects(m, "apple", flux2klein.NPUGeneration("apple"))
	if err != nil {
		return f, err
	}
	sizes := aspect.SizesOf(as)
	dir, err := ming.Prepare(ctx, ming.Setup{Dir: filepath.Join(chat.ModelsDir(), "Ming-Image"), Repo: base.Repo, Name: base.Name,
		ConvertOptions: ming.ConvertOptions{Image: ming.ImageOptions{DitFormat: m.Settings[imagegen.SettingDitFormat], Sizes: sizes}}, Log: e.Log})
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	return f, nil
}

// mingFam draws with Ming-Image.
type mingFam struct {
	g *generator
	m *ming.Model
}

func loadMing(ctx context.Context, g *generator, f airole.Files, e airole.LoadEnv) (family, error) {
	dir := f.Path("export")
	var err error
	if g.dev, _, err = llm.OpenDevice(ctx, llm.BackendCoreAI, e.Cache, placement(e)); err != nil {
		return nil, err
	}
	m, err := ming.Open(g.dev, dir, g.log)
	if err != nil {
		return nil, err
	}
	m.Logf = logfOf(g.log)
	as, err := flux2klein.NPUAspects(g.model, "apple", flux2klein.NPUGeneration("apple"))
	if err != nil {
		return nil, err
	}
	g.parse = func(spec string) (int, int, error) { return aspect.ParseOrSideIn(spec, as, 16) }
	g.sizes = points(m.Sizes())
	return &mingFam{g: g, m: m}, nil
}

func (x *mingFam) warm(ctx context.Context, r *run) error {
	sig := ming.Sigmas(ming.Steps, (r.size.X/16)*(r.size.Y/16))
	return x.drawSteps(ctx, r, 1, sig)
}

func (x *mingFam) draw(ctx context.Context, r *run) error {
	o := r.o
	if o.Negative != "" || o.Guidance > 1 {
		return errors.New("Ming-Image draws without classifier-free guidance at its default (Negative, Guidance)")
	}
	if len(o.References) > 0 {
		return errors.New("ai/imagegen: Ming-Image's edits are not supported yet (text to image only)")
	}
	steps := ming.Steps
	if o.Steps > 0 {
		steps = o.Steps
	}
	return x.drawSteps(ctx, r, steps, ming.Sigmas(steps, (r.size.X/16)*(r.size.Y/16)))
}

// drawSteps draws r's pictures in steps steps (sig its sigmas), a prompt after another.
func (x *mingFam) drawSteps(ctx context.Context, r *run, steps int, sig []float64) error {
	ctx = chat.WithModel(ctx, x.g.model)
	w, h := r.size.X, r.size.Y
	for i, prompt := range r.prompts {
		r.phase(imagegen.PhasePrompt)
		t := time.Now()
		cond, err := x.m.Encode(ctx, prompt)
		if err != nil {
			return err
		}
		r.out.Prompts += time.Since(t)
		xs := r.batch(i, i+1, steps, func(seed uint64) []float32 { return ming.Noise(seed, w, h) })
		report := r.stepsOf(sig)
		last := time.Now()
		lat, err := x.m.Image.Generate(ctx, cond, w, h, xs[0], steps, func(s int, _ []float32) {
			report(s, steps, time.Since(last))
			last = time.Now()
		})
		if err != nil {
			return err
		}
		r.latents(i, lat)
		r.phase(imagegen.PhaseDecode)
		t = time.Now()
		img, err := x.m.Image.Decode(ctx, lat, w, h)
		if err != nil {
			return err
		}
		if err := r.drawn(i, time.Since(t), ming.Picture(img, w, h)); err != nil {
			return err
		}
	}
	return nil
}

func (x *mingFam) close() error { return nil }
