package engine

import (
	"cmp"
	"context"
	"fmt"
	"image"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
)

// Anima (circlestone-labs/Anima): Qwen3-0.6B and Anima's LLM adapter read the prompt, the
// Cosmos-Predict2 2B DiT denoises the latents in flow-matching steps and the Qwen-Image VAE
// decodes them. AMD's NPU runs the export of tools/amd/iron_anima.py (NAME.amd-npu2 of the eight
// aspect ratios, here or in the sources); Apple's Neural Engine, Intel's NPU and Qualcomm's Hexagon
// NPU an export converted from the checkpoint (Core AI's of the eight aspect ratios; OpenVINO IR,
// or Core ML packages lowered to QNN as they load, of the size of the setting size); a model of
// device cpu a Core ML export on the CPU interpreter.

// animaTool is the script that exports Anima for AMD's NPU.
const animaTool = "tools/amd/iron_anima.py"

// animaDefaults are what model m draws with when a draw gives none: its settings (steps,
// guidance, sampler, cfg-sigmas, negative-guidance), anima.BaseDefaults for those it leaves out.
func animaDefaults(m chat.Model) (anima.Defaults, error) {
	d := anima.BaseDefaults
	bad := func(name, v string, err error) error {
		return fmt.Errorf("ai/imagegen: %s's setting %s %q: %v", m.Name, name, v, err)
	}
	if v := m.Settings[imagegen.SettingSteps]; v != "" {
		n, err := strconv.Atoi(v)
		if err == nil && n <= 0 {
			err = fmt.Errorf("not over 0")
		}
		if err != nil {
			return d, bad(imagegen.SettingSteps, v, err)
		}
		d.Steps = n
	}
	for name, p := range map[string]*float64{imagegen.SettingGuidance: &d.Guidance, imagegen.SettingNegativeGuidance: &d.NegativeGuidance} {
		if v := m.Settings[name]; v != "" {
			f, err := strconv.ParseFloat(v, 64)
			if err == nil && f < 1 {
				err = fmt.Errorf("under 1")
			}
			if err != nil {
				return d, bad(name, v, err)
			}
			*p = f
		}
	}
	if v := m.Settings[imagegen.SettingSampler]; v != "" {
		if v != "euler" && v != "dpm2m" {
			return d, bad(imagegen.SettingSampler, v, fmt.Errorf("euler or dpm2m"))
		}
		d.Sampling.Solver = v
	}
	if v, ok := m.Settings[imagegen.SettingCFGSigmas]; ok {
		d.Sampling.CFGMin, d.Sampling.CFGMax = 0, 0 // none: every step
		if v != "" && v != "none" {
			lo, hi, ok := strings.Cut(v, ",")
			a, err1 := strconv.ParseFloat(strings.TrimSpace(lo), 64)
			b, err2 := strconv.ParseFloat(strings.TrimSpace(hi), 64)
			if !ok || err1 != nil || err2 != nil || a > b || b <= 0 {
				return d, bad(imagegen.SettingCFGSigmas, v, fmt.Errorf("LO,HI with LO at most HI, or none"))
			}
			d.Sampling.CFGMin, d.Sampling.CFGMax = a, b
		}
	}
	return d, nil
}

// checkpointModel is the model of the definitions whose diffusion model is the file checkpoint
// (an Anima export's, ProgramManifest.Dit; AMD's checkpoint.json), when it is not m's: an export
// run by its directory is like Anima-Turbo (imagegen.Export) whatever it was made from, and draws
// as the model of its checkpoint, found by the file, not guessed from its name. m when none is.
func checkpointModel(m chat.Model, checkpoint string) chat.Model {
	if checkpoint == "" || checkpoint == m.File {
		return m
	}
	for _, c := range chat.Catalog {
		if c.Kind == chat.KindImage && strings.HasPrefix(c.Family, "anima") && c.File == checkpoint {
			return c
		}
	}
	return m
}

// animaVendor is the NPU's vendor whose sizes (models.yaml npu) a conversion for backend takes.
func animaVendor(backend string) string {
	switch backend {
	case llm.BackendCoreAI, llm.BackendCoreML:
		return "apple"
	case llm.BackendIntel:
		return "intel"
	}
	return "amd"
}

// animaOptions are the conversion's options the model's settings give, for backend.
func animaOptions(m chat.Model, backend string) (anima.ConvertOptions, error) {
	w, h, err := anima.ParseAspectOf(m, animaVendor(backend), setting(m, imagegen.SettingSize, "1:1"))
	if err != nil {
		return anima.ConvertOptions{}, err
	}
	o := anima.ConvertOptions{Backend: backend, Width: w, Height: h, Dit: setting(m, imagegen.SettingDit, m.File), Repo: m.Source(), Diffusers: m.With["diffusers"],
		TextFormat: m.Settings[imagegen.SettingTextFormat], DitFormat: m.Settings[imagegen.SettingDitFormat]}
	for name, p := range map[string]*int{imagegen.SettingDitGroup: &o.Group, imagegen.SettingQChunk: &o.QChunk} {
		if v := m.Settings[name]; v != "" {
			if *p, err = strconv.Atoi(v); err != nil {
				return o, fmt.Errorf("ai/imagegen: %s's setting %s: %w", m.Name, name, err)
			}
		}
	}
	if backend == llm.BackendCoreAI {
		// every aspect ratio in one export, the weights once (new-model-checklist.md 11.4): the
		// pinned one (animaSetup), else what the settings leave out is the recipe's when it is
		// converted (anima.Prepare)
		o.Sizes = aspect.SizesOf(anima.AspectsOf(m, "apple"))
		return o, nil
	}
	// Intel's NPU: what the recipe's intel.convert gives, the code's for the rest; Qualcomm's
	// Hexagon NPU: its qualcomm.convert, where the DiT over fixed rows (dit_rows) draws every
	// aspect ratio from one export too
	if err := anima.FromRecipe(m.Name, &o); err != nil {
		return o, err
	}
	if len(o.DitRows) > 0 {
		o.Sizes = aspect.SizesOf(aspect.All)
		o.Width, o.Height = 1024, 1024 // the manifest's own: the default 1:1
	}
	if o.QChunk == 0 {
		o.QChunk = 512 // M3: 25 % faster than 1024 at 1024 x 1024
	}
	return o, nil
}

// animaSetup is the Setup of Anima's export for backend, in the models' Anima: on Core AI the one
// models.yaml pins for its slot unless the settings name options of their own (anima.AppleSetup),
// converted with the recipe's values for what they leave out.
func animaSetup(e airole.PrepareEnv, backend string) (anima.Setup, error) {
	dir := filepath.Join(chat.ModelsDir(), "Anima")
	o, err := animaOptions(e.Model, backend)
	if err != nil {
		return anima.Setup{}, err
	}
	s := anima.Setup{Dir: dir, ConvertOptions: o}
	if backend == llm.BackendCoreAI {
		s = anima.AppleSetup(e.Model, dir, o)
	}
	s.Log = e.Log
	return s, nil
}

// ironSizesOf is anima.IronSizes of the IRON exports of model m's diffusion model (models.yaml
// file) alone: one made by hand from a release before, by the same name, draws none.
func ironSizesOf(m chat.Model) func(dir string) [][2]int {
	return func(dir string) [][2]int {
		if !chat.OfModelFile(m, filepath.Join(dir, "dit_blocks")) {
			return nil
		}
		return anima.IronSizes(dir)
	}
}

func prepareAnima(e airole.PrepareEnv) (f airole.Files, err error) {
	m := e.Model
	if dir := first(m.Programs[imagegen.ProgramExport]); dir != "" {
		f.Set("export", dir)
		return f, nil
	}
	cpu := e.NPU.CPU(m)
	if e.NPU.AMD() && !cpu {
		// the export of every aspect ratio, by the name of the model of the definitions
		dir, err := aspectsAMD(e.Ctx, e.Base, 1024, 1024, animaTool, ironSizesOf(e.Base), e.Log)
		if err != nil {
			return f, err
		}
		f.Set("export", dir)
		return f, nil
	}
	backend := e.NPU.Format
	if cpu {
		backend = llm.BackendCoreML // the CPU interpreter runs Core ML exports
	}
	if backend == "" {
		return f, fmt.Errorf("ai/imagegen: no NPU here converts %s (Apple's Neural Engine, Intel's NPU, Qualcomm's Hexagon NPU)", m.Name)
	}
	s, err := animaSetup(e, backend)
	if err != nil {
		return f, err
	}
	if backend == llm.BackendQNN {
		if gf, ok, err := prepareAnimaGGML(e, s); ok || err != nil {
			return gf, err
		}
	}
	dir, err := anima.Prepare(chat.WithModel(e.Ctx, e.Base), s)
	if err != nil {
		return f, err
	}
	f.Set("export", dir)
	return f, nil
}

// animaGen draws with Anima.
type animaGen struct {
	g    *generator
	name string // the model's (of the definitions), for the log
	dir  string
	// defaults are what a draw that gives none takes: the settings of the model of the export's
	// checkpoint (checkpointModel)
	defaults anima.Defaults
	sized    bool // an export of several sizes, opened at a size each
	// ggml is the ggml-hexagon package of the DiT (the export's text encoder and VAE), "" for
	// none (anima.OpenGGML)
	ggml string
	p    *anima.Pipeline
	at   image.Point
}

func loadAnima(ctx context.Context, g *generator, f airole.Files, e airole.LoadEnv) (family, error) {
	a := &animaGen{g: g, dir: f.Path("export"), name: e.Model, ggml: f.Path("ggml")}
	programs := anima.IsProgramExport(a.dir)
	vendor := "amd" // the sizes' names of the model's definition (models.yaml npu): the export's vendor's
	if programs {
		vendor = "apple"
	}
	g.parse = func(spec string) (int, int, error) { return anima.ParseAspectOf(e.Def, vendor, spec) }
	var sizes [][2]int
	g.amd = !programs
	if programs {
		man, err := anima.ReadProgramManifest(a.dir)
		if err != nil {
			return nil, err
		}
		sizes = man.SizeList()
		a.sized = len(sizes) > 1
		if !e.NPU.CPU(e.Def) {
			var opts []bonsaiai.Option
			if e.Cache != "" {
				opts = append(opts, bonsaiai.WithCacheDir(e.Cache))
			}
			if llm.AppleFormat(man.Backend) {
				// on Core AI (an older Core ML export is lowered to Core AI as it loads). One bonsaiai
				// process at a time uses the Neural Engine, as the other models' devices are opened
				// (llm.OpenDevice): beside a chat a stage of the VAE failed
				if err := llm.LockNPU(ctx); err != nil {
					return nil, err
				}
				opts = append(opts, bonsaiai.WithBackend(exportDevice(man.Backend, e.NPU)))
			} else if e.NPU.Device != "" {
				opts = append(opts, bonsaiai.WithBackend(e.NPU.Device))
				if e.NPU.Device == llm.BackendQNN {
					// the Hexagon NPU at its highest clocks while the model is open (a chat's
					// default polls the RPC and leaves the clocks to the driver): a DiT block of
					// 1024 x 1024 took 133 ms so, 159 with the chat's vote
					opts = append(opts, bonsaiai.WithPowerPolicy(bonsaiai.PowerPerformance))
				}
			}
			if g.dev, err = bonsaiai.Open(ctx, opts...); err != nil {
				return nil, err
			}
		}
	} else {
		sizes = anima.IronSizes(a.dir)
		a.sized = len(sizes) > 1
		var opts []bonsaiai.Option
		if e.Cache != "" {
			opts = append(opts, bonsaiai.WithCacheDir(e.Cache))
		}
		var err error
		if g.dev, err = openAMD(ctx, opts...); err != nil {
			return nil, err
		}
		iron.ShareExport(a.dir, logfOf(e.Log))
	}
	g.sizes = points(sizes)
	if len(g.sizes) == 0 {
		g.sizes = []image.Point{{}}
	}
	var checkpoint string
	if man, err := anima.ReadProgramManifest(a.dir); err == nil && man.Rows > 0 && a.sized {
		// a DiT over fixed rows (QNN's) opens at the size of its first picture, not the
		// export's first only to open again (at 512 x 512 the DiT of 4096 rows loaded for
		// nothing: 6 s)
		checkpoint = man.Dit
	} else {
		p, err := a.open(ctx, g.sizes[0])
		if err != nil {
			return nil, err
		}
		checkpoint = p.Checkpoint
		if !a.sized {
			g.sizes = []image.Point{{p.Dit.Width, p.Dit.Height}}
			a.at = g.sizes[0]
		}
	}
	m := checkpointModel(g.model, checkpoint)
	var err error
	if a.defaults, err = animaDefaults(m); err != nil {
		a.close()
		return nil, err
	}
	if m.Name != g.model.Name {
		g.logf("the export is of %s (%s): drawing with its settings", m.Name, checkpoint)
	}
	return a, nil
}

func (a *animaGen) open(ctx context.Context, size image.Point) (*anima.Pipeline, error) {
	if a.p != nil && a.at == size {
		return a.p, nil
	}
	prev := a.p // its programs the new size runs too are taken over (anima.Reopen)
	a.p = nil
	w, h := 0, 0
	if a.sized {
		w, h = size.X, size.Y // an export of several sizes draws at the size (one of a size alone at its own)
	}
	t0 := time.Now()
	var p *anima.Pipeline
	var err error
	if a.ggml != "" {
		if prev != nil {
			prev.Close()
		}
		p, err = anima.OpenGGML(ctx, a.g.dev, a.dir, a.ggml, w, h, a.g.log)
	} else {
		p, err = anima.Reopen(ctx, a.g.dev, a.dir, w, h, a.g.log, prev)
	}
	if err != nil {
		return nil, err
	}
	p.Logf = logfOf(a.g.log)
	a.g.logf("loaded %s (%dx%d) in %.1f s", filepath.Base(a.dir), p.Dit.Width, p.Dit.Height, time.Since(t0).Seconds())
	a.p, a.at = p, size
	return p, nil
}

func (a *animaGen) warm(ctx context.Context, r *run) error { return a.draw(ctx, r) }

func (a *animaGen) draw(ctx context.Context, r *run) error {
	o := r.o
	if a.p == nil || a.at != r.size {
		r.phase(imagegen.PhaseOpen)
	}
	t0 := time.Now()
	p, err := a.open(ctx, r.size)
	if err != nil {
		return err
	}
	r.opened(t0)
	if p.Dump, err = r.dumpDir(); err != nil {
		return err
	}
	d := a.defaults
	steps, guidance := cmp.Or(o.Steps, d.Steps), cmp.Or(o.Guidance, d.Guidance)
	if o.Negative != "" && guidance == 1 {
		if o.Guidance != 0 || d.NegativeGuidance <= 1 {
			return fmt.Errorf("a negative prompt: guidance 1 runs no classifier-free guidance; give a guidance over 1 to use it")
		}
		// a model that runs no guidance by default (a distilled one): a negative prompt asks for
		// some, at the weak scale its settings give, as a distilled model burns at a strong one
		guidance = d.NegativeGuidance
		a.g.logf("--negative: %s runs no guidance by default, so --guidance %g (give --guidance to change it)", cmp.Or(p.Checkpoint, a.g.name), guidance)
	}
	sig := anima.Sigmas(steps, cmp.Or(o.Shift, 3))
	smp := d.Sampling
	if o.Sampler != "" {
		smp.Solver = o.Sampler
	}
	var uncond []float32
	for i, prompt := range r.prompts {
		r.phase(imagegen.PhasePrompt)
		t := time.Now()
		cond, err := p.Encode(ctx, prompt)
		if err != nil {
			return err
		}
		if guidance != 1 && uncond == nil {
			if uncond, err = p.EncodeNegative(ctx, o.Negative); err != nil {
				return err
			}
			a.g.logf("classifier-free guidance %g: the DiT twice a step", guidance)
		}
		r.out.Prompts += time.Since(t)
		if i == 0 {
			if len(o.CFGSigmas) > 0 {
				if len(o.CFGSigmas) != 2 || uncond == nil {
					return fmt.Errorf("--cfg-sigmas: give LO,HI, with a --guidance over 1")
				}
				smp.CFGMin, smp.CFGMax = o.CFGSigmas[0], o.CFGSigmas[1]
			}
			if uncond != nil && smp.CFGMax > 0 {
				n := 0
				for _, sg := range sig[:steps] {
					if sg >= smp.CFGMin && sg <= smp.CFGMax {
						n++
					}
				}
				a.g.logf("%s, guidance at %d of %d steps (sigma %g to %g)", cmp.Or(smp.Solver, "euler"), n, steps, smp.CFGMin, smp.CFGMax)
			}
		}
		xs := r.batch(i, i+1, steps, p.Noise)
		step := r.stepsOf(sig)
		x, err := p.Denoise(ctx, cond, uncond, guidance, xs[0], sig, smp, func(i int, d time.Duration) { step(i, steps, d) })
		if err != nil {
			return err
		}
		r.latents(i, x)
		r.phase(imagegen.PhaseDecode)
		p.Stage = r.stage
		t = time.Now()
		img, err := p.Decode(ctx, x)
		p.Stage = nil
		if err != nil {
			return err
		}
		if err := r.drawn(i, time.Since(t), img); err != nil {
			return err
		}
	}
	return nil
}

func (a *animaGen) close() error {
	if a.p == nil {
		return nil
	}
	err := a.p.Close()
	a.p = nil
	return err
}
