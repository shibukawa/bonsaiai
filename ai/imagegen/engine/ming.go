package engine

import (
	"context"
	"errors"
	"fmt"
	"image"
	"path/filepath"
	"slices"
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
// It edits a reference picture at the sizes of models.yaml npu.apple edits (the same export).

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
	edits, err := mingEdits(m)
	if err != nil {
		return f, err
	}
	dir, err := ming.Prepare(ctx, ming.Setup{Dir: filepath.Join(chat.ModelsDir(), "Ming-Image"), Repo: base.Repo, Name: base.Name,
		ConvertOptions: ming.ConvertOptions{Image: ming.ImageOptions{DitFormat: m.Settings[imagegen.SettingDitFormat], Sizes: sizes, Edits: edits}}, Log: e.Log})
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	return f, nil
}

// mingEdits are the sizes of m's edits on Apple's (models.yaml npu.apple edits): Ming edits from
// one reference of the picture's size ("1") alone.
func mingEdits(m chat.Model) ([][2]int, error) {
	es, err := flux2klein.NPUEdits(m, "apple", flux2klein.NPUGeneration("apple"))
	if err != nil {
		return nil, err
	}
	var out [][2]int
	for _, e := range es {
		if len(e.Refs) != 1 || len(e.Refs[0]) != 1 || e.Refs[0][0] != 1 {
			return nil, fmt.Errorf("ai/imagegen: %s edits from one reference of the picture's size (\"1\"); models.yaml npu.apple edits names %v at %d x %d", m.Name, e.Refs, e.Width, e.Height)
		}
		out = append(out, [2]int{e.Width, e.Height})
	}
	return out, nil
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
	// the edits the export holds: from one reference each
	if es := m.Edits(); len(es) > 0 {
		g.edits = true
		g.editSizes, g.editRefs = points(es), map[image.Point][][]int{}
		for _, s := range g.editSizes {
			g.editRefs[s] = [][]int{{1}}
		}
	}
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
func (x *mingFam) drawSteps(ctx context.Context, r *run, steps int, sig []float64) error {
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
		var cond ming.Cond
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

func (x *mingFam) close() error { return nil }
