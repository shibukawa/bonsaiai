package engine

import (
	"context"
	"errors"
	"fmt"
	"image"
	"path/filepath"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"slices"
)

// Ming-Image: 12 steps (the last from sigma 0 to 0, left out) without guidance, a prompt after
// another, from a prompt alone or an edit of one reference (its latents the second frame, its
// image tokens before the prompt where the export has the vision tower), on AMD's NPU: the export
// of tools/amd/iron_ming_dit.py of every size of models.yaml's npu.amd (its text encoder in text/).
// On Apple's Neural Engine the family is mingNEFam (below).

func prepareMing(e airole.PrepareEnv) (f airole.Files, err error) {
	m, base := e.Model, e.Base
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		f.Set("export", dir)
		return f, nil
	}
	if !e.NPU.AMD() {
		return prepareMingNE(e)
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
	if ming.IsExport(x.dir) { // Apple's (Core AI) export
		return loadMingNE(ctx, g, f, e)
	}
	if !ming.IsIronExport(x.dir) {
		return nil, fmt.Errorf("ai/imagegen: %s is no export of tools/amd/%s with its text encoder", x.dir, ming.AMDTool)
	}
	g.amd = true
	// the aspect ratios' names of models.yaml npu.amd.sizes (any of the export's sizes as WxH too)
	as, aerr := flux2klein.NPUAspects(e.Def, "amd", flux2klein.NPUGeneration("amd"))
	if aerr != nil {
		as = aspect.All
	}
	g.parse = func(spec string) (int, int, error) { return aspect.ParseOrSideIn(spec, as, 16) }
	g.sizes = points(ming.Sizes(x.dir))
	if es := ming.EditSizes(x.dir); len(es) > 0 { // the ~1 MP sizes: an edit of one reference
		g.edits, g.editSizes = true, points(es)
	}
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
	if len(o.References) > 1 {
		return fmt.Errorf("ai/imagegen: Ming-Image edits from one reference, not %d", len(o.References))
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
	// an edit's reference: its latents once (the VAE's encoder), the second frame of every step,
	// and its image tokens once (the vision tower), before each prompt in the text encoder
	var ref []float32
	var seen *ming.Vision
	if len(r.o.References) == 1 {
		if !p.CanEdit() {
			return fmt.Errorf("ai/imagegen: Ming-Image's export draws edits at %s, not %dx%d", sizeList(x.g.EditSizes()), r.size.X, r.size.Y)
		}
		r.phase(imagegen.PhaseReferences)
		t := time.Now()
		var err error
		if ref, err = p.EncodeImage(ctx, r.o.References[0]); err != nil {
			return err
		}
		if p.CanSee() {
			if seen, err = p.SeeImage(ctx, r.o.References[0]); err != nil {
				return err
			}
		}
		r.out.References = time.Since(t)
		x.g.logf("reference in %.2f s", r.out.References.Seconds())
	}
	for i, prompt := range r.prompts {
		r.phase(imagegen.PhasePrompt)
		t := time.Now()
		cond, err := p.EncodeEdit(ctx, prompt, seen)
		if err != nil {
			return err
		}
		r.out.Prompts += time.Since(t)
		xs := r.batch(i, i+1, len(sig)-1, p.Noise)
		var lat []float32
		if ref != nil {
			lat, err = p.GenerateEdit(ctx, cond, xs[0], ref, sig, ming.StepFunc(r.stepsOf(sig)))
		} else {
			lat, err = p.Generate(ctx, cond, xs[0], sig, ming.StepFunc(r.stepsOf(sig)))
		}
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

func sizeList(ps []image.Point) string {
	s := make([]string, len(ps))
	for i, p := range ps {
		s[i] = fmt.Sprintf("%dx%d", p.X, p.Y)
	}
	return strings.Join(s, ", ")
}

func (x *mingFam) close() error {
	if x.p == nil {
		return nil
	}
	err := x.p.Close()
	x.p = nil
	return err
}

// Ming-Image on Apple's Neural Engine: Ling (a 16B mixture of experts, its experts on the CPU in MXFP4) reads the prompt and
// the learned queries, a connector and a Z-Image DiT draw, 12 steps without guidance, on Apple's
// Neural Engine alone (internal/imagegen/ming): a Core AI export converted from the checkpoint.
// It edits a reference picture at the sizes of models.yaml npu.apple edits (the same export).

func prepareMingNE(e airole.PrepareEnv) (f airole.Files, err error) {
	m, base := e.Model, e.Base
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		f.Set("export", dir)
		return f, nil
	}
	if e.NPU.Format == llm.BackendQNN {
		return prepareMingQNN(e)
	}
	if e.NPU.Format != llm.BackendCoreAI {
		return f, fmt.Errorf("ai/imagegen: %s runs on AMD's NPU, Apple's Neural Engine and Qualcomm's Hexagon NPU; not yet on %s", m.Name, e.NPU.Format)
	}
	ctx := chat.WithModel(e.Ctx, base)
	// every size and edit of models.yaml npu.apple: the export pinned for its slot unless a setting
	// names the DiT's format, which a build makes
	s, err := ming.AppleSlotSetup(m, flux2klein.NPUGeneration("apple"), filepath.Join(chat.ModelsDir(), "Ming-Image"), m.Settings[imagegen.SettingDitFormat])
	if err != nil {
		return f, fmt.Errorf("ai/imagegen: %w", err)
	}
	s.Repo, s.Name, s.Log = base.Repo, base.Name, e.Log
	dir, err := ming.Prepare(ctx, s)
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	return f, nil
}

// mingNEFam draws with Ming-Image.
type mingNEFam struct {
	g *generator
	m *ming.NEModel
	// qnn is an export for Qualcomm's Hexagon NPU, whose programs compile as they first load:
	// Warm draws text to image (an edit's programs compile at its first picture)
	qnn bool
}

func loadMingNE(ctx context.Context, g *generator, f airole.Files, e airole.LoadEnv) (family, error) {
	dir := f.Path("export")
	_, qnn, err := ming.ReadQNNInfo(filepath.Join(dir, ming.ImageDir))
	if err != nil {
		return nil, err
	}
	vendor := "apple"
	if qnn {
		vendor = "qualcomm"
		if g.dev, err = openQNN(ctx, e); err != nil {
			return nil, err
		}
	} else if g.dev, _, err = llm.OpenDevice(ctx, llm.BackendCoreAI, e.Cache, placement(e)); err != nil {
		return nil, err
	}
	m, err := ming.OpenNE(g.dev, dir, g.log)
	if err != nil {
		return nil, err
	}
	m.Logf = logfOf(g.log)
	if gg := f.Path("ggml"); gg != "" {
		if err := m.UseGGML(ctx, gg); err != nil {
			return nil, err
		}
	}
	switch v := setting(g.model, imagegen.SettingDitAhead, "on"); v {
	case "on":
	case "off": // one of the DiT's groups held at a time: less memory, slower steps
		m.Image.DitAhead = false
	default:
		return nil, fmt.Errorf("ai/imagegen: %s's setting %s is on or off, not %q", g.name, imagegen.SettingDitAhead, v)
	}
	as, err := flux2klein.NPUAspects(g.model, vendor, flux2klein.NPUGeneration(vendor))
	if err != nil {
		return nil, err
	}
	g.parse = func(spec string) (int, int, error) { return aspect.ParseOrSideIn(spec, as, 16) }
	g.sizes = points(m.Sizes())
	// the edits the export holds: from one reference each
	if es := m.Edits(); len(es) > 0 {
		g.edits = true
		g.editSizes, g.editRefs = points(es), map[image.Point][][]int{}
		for _, s := range g.editSizes {
			g.editRefs[s] = [][]int{{1}}
		}
	}
	return &mingNEFam{g: g, m: m, qnn: qnn}, nil
}

func (x *mingNEFam) warm(ctx context.Context, r *run) error {
	if x.qnn {
		r.o.References = nil
	}
	sig := ming.Sigmas(ming.Steps, (r.size.X/16)*(r.size.Y/16))
	return x.drawSteps(ctx, r, 1, sig)
}

func (x *mingNEFam) draw(ctx context.Context, r *run) error {
	o := r.o
	if o.Negative != "" || o.Guidance > 1 {
		return errors.New("Ming-Image draws without classifier-free guidance at its default (Negative, Guidance)")
	}
	if len(o.References) > 1 {
		return fmt.Errorf("ai/imagegen: Ming-Image edits from one reference picture, not %d", len(o.References))
	}
	steps := ming.Steps
	if o.Steps > 0 {
		steps = o.Steps
	}
	return x.drawSteps(ctx, r, steps, ming.Sigmas(steps, (r.size.X/16)*(r.size.Y/16)))
}

// drawSteps draws r's pictures in steps steps (sig its sigmas), a prompt after another; an edit's
// (a reference picture) with the reference read with each prompt (the vision tower's rows sit
// among the prompt's in Ling).
func (x *mingNEFam) drawSteps(ctx context.Context, r *run, steps int, sig []float64) error {
	ctx = chat.WithModel(ctx, x.g.model)
	w, h := r.size.X, r.size.Y
	var refImg image.Image
	if len(r.o.References) > 0 {
		refImg = r.o.References[0]
		if !slices.Contains(x.m.Edits(), [2]int{w, h}) {
			return fmt.Errorf("ai/imagegen: %s here edits at %v, not %d x %d", x.g.name, x.m.Edits(), w, h)
		}
	}
	for i, prompt := range r.prompts {
		r.phase(imagegen.PhasePrompt)
		t := time.Now()
		var cond ming.NECond
		var ref []float32
		var err error
		if refImg != nil {
			r.phase(imagegen.PhaseReferences)
			cond, ref, err = x.m.Edit(ctx, prompt, refImg, w, h)
		} else {
			cond, err = x.m.Encode(ctx, prompt)
		}
		if err != nil {
			return err
		}
		r.out.Prompts += time.Since(t)
		xs := r.batch(i, i+1, steps, func(seed uint64) []float32 { return ming.Noise(seed, w, h) })
		report := r.stepsOf(sig)
		last := time.Now()
		lat, err := x.m.Image.GenerateEdit(ctx, cond, w, h, xs[0], ref, steps, func(s int, _ []float32) {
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

func (x *mingNEFam) close() error { return x.m.Close() }
