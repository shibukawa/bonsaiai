package engine

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/ai/sound"
	"github.com/shibukawa/bonsaiai/ai/sound/internal/bridge"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/chain"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/sfx"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// prepareEffect prepares a sound effects model (sound.Effect's settings).
func prepareEffect(e airole.PrepareEnv) (f airole.Files, err error) {
	cpu := e.NPU.CPU(e.Model)
	var p sfx.Paths
	if e.NPU.AMD() && !cpu {
		// the export of the model of the definitions (moss-soundeffect:8gb's own), its text
		// encoder in the format asked for, else its recipe's
		if p, err = sfx.PrepareAMD(chat.WithModel(e.Ctx, e.Base), e.Base, e.Model.Settings["text-format"], e.Log); err != nil {
			return f, err
		}
	} else if gf, ok, err := prepareEffectGGML(e); ok || err != nil {
		return gf, err
	} else {
		backend := llm.BackendCoreML // what the CPU interpreter runs
		if !cpu {
			if backend, err = programFormat(e.NPU); err != nil {
				return f, err
			}
		}
		if p, err = sfx.Prepare(e.Ctx, sfx.Setup{Dir: e.Dir, Repo: e.Model.Source(), Machine: e.Base.Machine,
			TextFormat: e.Model.Settings["text-format"], DitFormat: e.Model.Settings["dit-format"], Backend: backend, Model: e.Base.Name, Log: e.Log}); err != nil {
			return f, err
		}
	}
	f.Set("dir", p.Dir)
	f.Set("text", p.Text...)
	f.Set("context", p.Context)
	f.Set("blocks", p.Blocks...)
	if len(p.Frames) > 0 {
		f.SetValue("frames", joinInts(p.Frames))
	}
	for n, blocks := range p.Windows { // the longer windows' programs of their own (QNN's)
		f.Set(windowKey(n), blocks...)
	}
	f.Set("textkv", p.TextKV)
	f.Set("stages", p.Stages...)
	f.Set("tables", p.Tables)
	f.Set("tokenizer", p.Tokenizer)
	f.Set("host-text", p.Host[""]...)
	f.Set("host-dit", p.Host["dit."]...)
	if p.AMD {
		f.SetValue("amd", "true")
	}
	addEffectGGML(e, &f)
	return f, nil
}

// windowKey is the files' key of the DiT's programs over frames latents, a window of their own
// (sfx.Paths.Windows).
func windowKey(frames int) string { return "blocks-" + sfx.LengthFunction(frames) }

func loadEffect(ctx context.Context, f airole.Files, e airole.LoadEnv) (io.Closer, error) {
	p := sfx.Paths{Dir: f.Path("dir"), Text: f.Paths["text"], Context: f.Path("context"), Blocks: f.Paths["blocks"],
		Stages: f.Paths["stages"], Tables: f.Path("tables"), Tokenizer: f.Path("tokenizer"), AMD: f.Values["amd"] == "true",
		TextKV: f.Path("textkv")}
	if t, d := f.Paths["host-text"], f.Paths["host-dit"]; len(t) > 0 || len(d) > 0 {
		p.Host = map[string][]string{"": t, "dit.": d}
	}
	var err error
	if p.Frames, err = splitInts(f.Values["frames"]); err != nil {
		return nil, err
	}
	for _, n := range p.Frames {
		if blocks := f.Paths[windowKey(n)]; len(blocks) > 0 {
			if p.Windows == nil {
				p.Windows = map[int][]string{}
			}
			p.Windows[n] = blocks
		}
	}
	cfg, err := sfx.TextConfig(p.Dir)
	if err != nil {
		return nil, err
	}
	p.TextCfg = cfg
	g := &effectGenerator{p: p, model: e.Model, cpu: e.NPU.CPU(e.Def), allow: e.AllowOffNPU, log: e.Log}
	switch {
	case g.cpu:
	case p.AMD:
		g.dev, err = bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	default:
		g.dev, err = openNPU(ctx, e.NPU, e.Cache)
	}
	if err != nil {
		return nil, err
	}
	if g.g, err = sfx.Open(p, g.dev); err != nil {
		g.Close()
		return nil, err
	}
	if dir := f.Path("ggml"); dir != "" {
		// the DiT on ggml's graphs (qualcomm.ggml), the other programs the package's
		if g.gg, err = sfx.OpenGGMLDiT(ctx, dir); err != nil {
			g.Close()
			return nil, err
		}
	}
	return bridge.Wrap["sfx"](g), nil
}

// effectGenerator is a sound effects model of the engine (sound.EffectGenerator's). It runs one
// request at a time; others wait, told who is using it (bonsaiaid's clients that share it).
type effectGenerator struct {
	turn  syncx.Turn
	g     *sfx.Generator
	p     sfx.Paths
	dev   *bonsaiai.Device
	model string
	// cpu: the model's device is cpu; allow: programs placed off the NPU are run
	cpu, allow bool
	log        io.Writer
	// gg, when set, is the DiT on ggml's graphs (sfx.LoadGGML in place of Load)
	gg *sfx.GGMLDiT
}

// encode is the generator's Encode, or EncodeGGML with the text encoder's layers on ggml's graphs.
func (g *effectGenerator) encode(ctx context.Context, prompt string, seconds float64, loaded func(string, runner.Program, time.Duration)) ([]float32, []int32, error) {
	if g.gg != nil {
		return g.g.EncodeGGML(prompt, seconds, g.gg)
	}
	return g.g.Encode(ctx, prompt, seconds, loaded)
}

// load is the generator's Load, or LoadGGML with the DiT on ggml's graphs.
func (g *effectGenerator) load(ctx context.Context, frames int, loaded func(string, runner.Program, time.Duration)) error {
	if g.gg != nil {
		return g.g.LoadGGML(ctx, frames, g.gg, loaded)
	}
	return g.g.Load(ctx, frames, loaded)
}

func (g *effectGenerator) Model() string    { return g.model }
func (g *effectGenerator) OnCPU() bool      { return g.cpu }
func (g *effectGenerator) Programs() string { return g.p.String() }

// placement is what loading programs says of where they run.
type placement struct {
	cpu          bool
	dev          *bonsaiai.Device
	off, unknown []string
}

// note is sfx's loaded: what Core ML puts off the NPU, the programs it says run partly
// elsewhere (off) and those it could not tell about (unknown: MLComputePlan fails or times out
// while the Neural Engine is busy compiling, which is not a placement off the NPU).
func (pl *placement) note(name string, pr runner.Program, _ time.Duration) {
	if pl.dev == nil || pr.OnNPU() {
		return
	}
	p, ok := pr.(interface {
		Placement() (known bool, ops []string, reason string)
	})
	if !ok {
		pl.off = append(pl.off, name)
		return
	}
	known, ops, reason := p.Placement()
	switch {
	case !known:
		pl.unknown = append(pl.unknown, fmt.Sprintf("%s (%s)", name, reason))
	default:
		pl.off = append(pl.off, fmt.Sprintf("%s: %s", name, strings.Join(ops, ", ")))
	}
}

func (pl *placement) where() string {
	switch {
	case pl.cpu:
		return "on the CPU interpreter"
	case len(pl.off) > 0:
		return "NOT all on the NPU"
	case len(pl.unknown) > 0:
		return "placement not known"
	}
	return "all on the NPU"
}

// check logs the programs whose placement is not known and refuses those off the NPU unless
// allowed; it starts again for the next programs.
func (g *effectGenerator) check(pl *placement) error {
	for _, u := range pl.unknown {
		logf(g.log)("  placement not known, going on: %s", u)
	}
	off := pl.off
	pl.off, pl.unknown = nil, nil
	return checkNPU(g.log, g.allow, off)
}

func (g *effectGenerator) Generate(ctx context.Context, description string, o sound.EffectOptions) (sound.EffectSound, error) {
	prompt := strings.TrimSpace(description)
	if prompt == "" {
		return sound.EffectSound{}, errors.New("sound: a description of the sound is needed")
	}
	d := cmp.Or(o.Duration, 10*time.Second)
	seconds := math.Round(d.Seconds()*10) / 10
	if most := g.g.MaxSeconds(); seconds <= 0 || seconds > float64(most) {
		return sound.EffectSound{}, fmt.Errorf("sound: a duration of %v: more than 0, up to %ds with %s", d, most, g.model)
	}
	if o.Steps < 0 {
		return sound.EffectSound{}, fmt.Errorf("sound: %d steps", o.Steps)
	}
	// over the shortest window that holds the sound (30 or 60 seconds), in fewer steps
	// over a longer one when none are asked for (sfx.StepsFor)
	frames := g.g.FramesFor(seconds)
	steps := cmp.Or(o.Steps, sfx.StepsFor(frames))
	tell := func(p sound.EffectProgress) {
		if o.Progress != nil {
			o.Progress(p)
		}
	}
	unlock, err := g.turn.LockFor(ctx, g.model, "generating a sound effect")
	if err != nil {
		return sound.EffectSound{}, err
	}
	defer unlock()
	pl := &placement{cpu: g.cpu, dev: g.dev}
	st := sound.EffectStats{Seconds: seconds, Steps: steps}
	// the description first: the text encoder's programs are let go before the DiT's are loaded
	tell(sound.EffectProgress{Stage: sound.EffectReading})
	t0 := time.Now()
	text, ids, err := g.encode(ctx, prompt, seconds, pl.note)
	if err != nil {
		return sound.EffectSound{}, err
	}
	st.Text, st.Tokens, st.Cut = time.Since(t0), len(ids), len(ids) >= sfx.PromptRows
	tell(sound.EffectProgress{Stage: sound.EffectRead, Tokens: len(ids), Took: st.Text, Where: pl.where()})
	if err := g.check(pl); err != nil {
		return sound.EffectSound{}, err
	}
	// the DiT's programs of the length the sound is denoised over (sfx.LengthFor), those of
	// another length let go
	if !g.g.Loaded(frames) {
		// a Mac's and the Hexagon NPU's longer window compiles at its first load; AMD's graphs, the CPU interpreter none
		tell(sound.EffectProgress{Stage: sound.EffectLoading, Compiles: frames != sfx.Frames && !g.p.AMD && !g.cpu})
		t0 = time.Now()
		if err := g.load(ctx, frames, pl.note); err != nil {
			return sound.EffectSound{}, err
		}
		st.Load = time.Since(t0)
		tell(sound.EffectProgress{Stage: sound.EffectLoaded, Took: st.Load, Where: pl.where()})
		if err := g.check(pl); err != nil {
			return sound.EffectSound{}, err
		}
	}
	st.Seed = o.Seed
	if st.Seed == 0 {
		st.Seed = rand.Uint64()
	}
	t0 = time.Now()
	samples, err := g.g.Generate(ctx, text, seconds, sfx.Options{Steps: steps, CFG: o.CFG, Shift: o.Shift, Seed: st.Seed,
		Step: func(i, n int, took time.Duration) {
			tell(sound.EffectProgress{Stage: sound.EffectStep, Step: i + 1, Steps: n, Took: took})
		}})
	if err != nil {
		return sound.EffectSound{}, err
	}
	st.Took = time.Since(t0)
	if o.Fade > 0 {
		fadeOut(samples, 1, int(o.Fade.Seconds()*sfx.SampleRate))
	}
	return sound.EffectSound{Samples: samples, Rate: sfx.SampleRate, Stats: st}, nil
}

func (g *effectGenerator) Warm(ctx context.Context) error {
	unlock, err := g.turn.LockFor(ctx, g.model, "compiling its programs")
	if err != nil {
		return err
	}
	defer unlock()
	// a bar for each program it loads (and so compiles), as ai.Plan's row of it shows them
	ctx = chain.WithLoadBars(ctx, console.LogOf(ctx, nil))
	if _, _, err := g.encode(ctx, "rain", 1, nil); err != nil {
		return err
	}
	// the window of up to 30 seconds' functions (the default duration's); the longer window's
	// compile at their first load (sfx.Lengths: 7 min for 60 s on an M3), not here
	return g.load(ctx, g.g.FramesFor(10), nil)
}

// MaxSeconds is the longest sound the model's programs make (sfx: 60 with the Core AI
// programs of several windows or the Hexagon NPU's programs of a window each, 30 with programs over 30 seconds alone).
func (g *effectGenerator) MaxSeconds() int { return g.g.MaxSeconds() }

// joinInts and splitInts are a list of whole numbers as a value of airole.Files ("250,500").
func joinInts(v []int) string {
	s := make([]string, len(v))
	for i, n := range v {
		s[i] = strconv.Itoa(n)
	}
	return strings.Join(s, ",")
}

func splitInts(s string) ([]int, error) {
	if s == "" {
		return nil, nil
	}
	var out []int
	for _, f := range strings.Split(s, ",") {
		n, err := strconv.Atoi(f)
		if err != nil {
			return nil, fmt.Errorf("sfx: the lengths %q: %w", s, err)
		}
		out = append(out, n)
	}
	return out, nil
}

func (g *effectGenerator) Close() error {
	unlock, _ := g.turn.Lock(context.Background(), "", "closing", nil) // after the call running
	defer unlock()
	var err error
	if g.g != nil {
		err = g.g.Close()
		g.g = nil
	}
	if g.gg != nil {
		g.gg.Close()
		g.gg = nil
	}
	if g.dev != nil {
		g.dev.Close()
		g.dev = nil
	}
	return err
}
