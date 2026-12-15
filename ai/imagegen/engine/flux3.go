package engine

import (
	"context"
	"errors"
	"fmt"
	"image"
	"path/filepath"
	"time"

	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
)

// FLUX.3 klein: 16 flow-map steps without guidance, a prompt after another, from a prompt alone.
// AMD's NPU runs the export of tools/amd/iron_flux3klein.py of every size of models.yaml's
// npu.amd (one export, from the shared layers or made with IRON); Apple's Neural Engine a Core AI
// export of every size of npu.apple, converted from the checkpoint (with the DiT's lut8 tables
// fitted to the activations when the exports' directory or a source holds flux3klein.StatsFile).

func prepareFlux3(e airole.PrepareEnv) (f airole.Files, err error) {
	m, base := e.Model, e.Base
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		f.Set("export", dir)
		return f, nil
	}
	if e.NPU.CPU(m) {
		return f, fmt.Errorf("ai/imagegen: %s runs on the NPU alone (not on the CPU)", m.Name)
	}
	ctx := chat.WithModel(e.Ctx, base)
	var dir string
	switch {
	case e.NPU.AMD():
		as, err := flux2klein.NPUAspects(m, "amd", flux2klein.NPUGeneration("amd"))
		if err != nil {
			return f, err
		}
		dir, err = flux3klein.PrepareAMD(ctx, base, aspect.SizesOf(as), as[0].Width, as[0].Height, e.Log)
		if err != nil {
			return f, err
		}
	case e.NPU.Format == llm.BackendCoreAI:
		s, err := flux3Setup(e)
		if err != nil {
			return f, err
		}
		if dir, err = flux3klein.Prepare(ctx, s); err != nil {
			return f, err
		}
	case e.NPU.Format == llm.BackendQNN:
		return prepareFlux3QNN(e)
	default:
		return f, fmt.Errorf("ai/imagegen: %s runs on AMD's NPU, Apple's Neural Engine and Qualcomm's Hexagon NPU; not yet on %s", m.Name, e.NPU.Format)
	}
	f.Set("export", dir)
	return f, nil
}

// flux3Setup is the Setup of FLUX.3 klein's Core AI export of every size of models.yaml
// npu.apple: the one models.yaml pins for its slot unless the settings name formats
// (text-format, dit-format), which a build makes.
func flux3Setup(e airole.PrepareEnv) (flux3klein.Setup, error) {
	m := e.Model
	s, err := flux3klein.AppleSlotSetup(m, flux2klein.NPUGeneration("apple"), filepath.Join(chat.ModelsDir(), "FLUX.3-klein"),
		m.Settings[imagegen.SettingTextFormat], m.Settings[imagegen.SettingDitFormat])
	if err != nil {
		return s, err
	}
	s.Repo, s.Name, s.Log = e.Base.Repo, e.Base.Name, e.Log
	return s, nil
}

// flux3 draws with FLUX.3 klein.
type flux3 struct {
	g   *generator
	dir string
	// ggml is the ggml-hexagon package of the text encoder and the DiT (the export's VAE), "" for
	// none (flux3klein.OpenGGML)
	ggml string
	p    *flux3klein.Pipeline
	at   image.Point
}

func loadFlux3(ctx context.Context, g *generator, f airole.Files, e airole.LoadEnv) (family, error) {
	x := &flux3{g: g, dir: f.Path("export"), ggml: f.Path("ggml")}
	var err error
	g.amd = flux3klein.IsIronExport(x.dir)
	if g.amd {
		as, err := flux2klein.NPUAspects(g.model, "amd", flux2klein.NPUGeneration("amd"))
		if err != nil {
			return nil, err
		}
		g.parse = func(spec string) (int, int, error) { return aspect.ParseOrSideIn(spec, as, 16) }
		if s := flux3klein.IronSizes(x.dir); len(s) > 0 {
			g.sizes = points(s)
		} else {
			g.sizes = points(aspect.SizesOf(as))
		}
		if g.dev, err = openAMD(ctx); err != nil {
			return nil, err
		}
		iron.ShareExport(x.dir, logfOf(e.Log))
	} else {
		man, err := flux3klein.ReadProgramManifest(x.dir)
		if err != nil {
			return nil, err
		}
		vendor := "apple"
		if man.Backend == llm.BackendQNN {
			vendor = "qualcomm"
		}
		as, err := flux2klein.NPUAspects(g.model, vendor, flux2klein.NPUGeneration(vendor))
		if err != nil {
			return nil, err
		}
		g.parse = func(spec string) (int, int, error) { return aspect.ParseOrSideIn(spec, as, 16) }
		g.sizes = points(man.Sizes())
		if man.Backend == llm.BackendQNN {
			if g.dev, err = openQNN(ctx, e); err != nil {
				return nil, err
			}
		} else if g.dev, _, err = llm.OpenDevice(ctx, llm.BackendCoreAI, e.Cache, placement(e)); err != nil {
			return nil, err
		}
	}
	if len(g.sizes) == 0 {
		return nil, fmt.Errorf("ai/imagegen: the export %s draws no size", x.dir)
	}
	p, err := x.open(ctx, g.sizes[0])
	if err != nil {
		return nil, err
	}
	if !p.Manifest().FittedTables && p.Manifest().Backend != llm.BackendQNN { // lut8's tables
		g.logf("note: the export's DiT tables are spaced evenly (no activation statistics when it was converted): fine detail may change")
	}
	return x, nil
}

func (x *flux3) open(ctx context.Context, size image.Point) (*flux3klein.Pipeline, error) {
	if x.p != nil && x.at == size {
		return x.p, nil
	}
	if x.p != nil {
		x.p.Close()
		x.p = nil
	}
	t0 := time.Now()
	var p *flux3klein.Pipeline
	var err error
	if x.ggml != "" {
		p, err = flux3klein.OpenGGML(chat.WithModel(ctx, x.g.model), x.g.dev, x.dir, x.ggml, size.X, size.Y, x.g.log)
	} else {
		p, err = flux3klein.Open(chat.WithModel(ctx, x.g.model), x.g.dev, x.dir, size.X, size.Y, x.g.log)
	}
	if err != nil {
		return nil, err
	}
	p.Logf = logfOf(x.g.log)
	x.g.logf("loaded %s (%dx%d) in %.1f s", filepath.Base(x.dir), size.X, size.Y, time.Since(t0).Seconds())
	x.p, x.at = p, size
	return p, nil
}

func (x *flux3) warm(ctx context.Context, r *run) error {
	sc, err := flux3klein.ScheduleOf(x.g.model.Settings)
	if err != nil {
		return err
	}
	return x.drawSteps(ctx, r, sc.Sigmas()[:2])
}

func (x *flux3) draw(ctx context.Context, r *run) error {
	o := r.o
	sc, err := flux3klein.ScheduleOf(x.g.model.Settings) // models.yaml settings: steps, shift
	if err != nil {
		return err
	}
	if o.Negative != "" || o.Guidance > 1 {
		return fmt.Errorf("%s is distilled: it runs no classifier-free guidance (Negative, Guidance)", x.g.model.Name)
	}
	if o.Steps != 0 && o.Steps != sc.Steps {
		return fmt.Errorf("%s is distilled for %d steps (Steps; models.yaml settings: steps)", x.g.model.Name, sc.Steps)
	}
	if len(o.References) > 0 {
		return errors.New("ai/imagegen: FLUX.3 klein's edits are not supported yet (text to image only)")
	}
	return x.drawSteps(ctx, r, sc.Sigmas())
}

// drawSteps draws r's pictures over sig, a prompt after another.
func (x *flux3) drawSteps(ctx context.Context, r *run, sig []float64) error {
	ctx = chat.WithModel(ctx, x.g.model)
	if x.p == nil || x.at != r.size {
		r.phase(imagegen.PhaseOpen)
	}
	t0 := time.Now()
	p, err := x.open(ctx, r.size)
	if err != nil {
		return err
	}
	r.opened(t0)
	if p.Dump, err = r.dumpDir(); err != nil {
		return err
	}
	for i, prompt := range r.prompts {
		r.phase(imagegen.PhasePrompt)
		t := time.Now()
		cond, err := p.Encode(ctx, prompt)
		if err != nil {
			return err
		}
		r.out.Prompts += time.Since(t)
		xs := r.batch(i, i+1, len(sig)-1, p.Noise)
		lat, err := p.Generate(ctx, cond, xs[0], sig, r.stepsOf(sig))
		if err != nil {
			return err
		}
		r.latents(i, lat)
		r.phase(imagegen.PhaseDecode)
		t = time.Now()
		img, err := p.Decode(ctx, cond, lat, r.stage)
		if err != nil {
			return err
		}
		if err := r.drawn(i, time.Since(t), img); err != nil {
			return err
		}
	}
	return nil
}

func (x *flux3) close() error {
	if x.p == nil {
		return nil
	}
	err := x.p.Close()
	x.p = nil
	return err
}
