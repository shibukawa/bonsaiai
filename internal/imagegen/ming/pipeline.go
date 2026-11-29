package ming

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"io"
	"math"
	"path/filepath"
	"time"

	"github.com/shibukawa/hwnpu"
	"github.com/shibukawa/hwnpu/internal/console"
	"github.com/shibukawa/hwnpu/internal/imagegen/ming/mil"
	"github.com/shibukawa/hwnpu/internal/llm"
	"github.com/shibukawa/hwnpu/internal/llm/runner"
)

// Pipeline draws pictures with ConvertImage's programs: the caption's program once, the DiT's
// groups each step (each loaded for its turn, on Core AI the next one while one runs), the VAE's
// stages; the timestep's embedding and every block's modulation in float32 on the host, from
// root's transformer/.
type Pipeline struct {
	m     *ImageManifest
	dir   string
	root  string
	dev   *hwnpu.Device
	ahead bool
	log   io.Writer
	logf  func(string, ...any)
}

// OpenImage opens the export dir of ConvertImage for Ming-Image's folder root, on dev (nil: the
// CPU interpreter, which needs a Core ML export).
func OpenImage(dev *hwnpu.Device, dir, root string, log io.Writer) (*Pipeline, error) {
	m, err := ReadImageManifest(dir)
	if err != nil {
		return nil, err
	}
	p := &Pipeline{m: m, dir: dir, root: root, dev: dev, log: log, logf: func(string, ...any) {}}
	if log != nil {
		p.logf = func(f string, a ...any) { fmt.Fprintf(log, f+"\n", a...) }
	}
	if dev != nil {
		p.ahead = runner.Ahead(dev)
	}
	return p, nil
}

func (p *Pipeline) open(ctx context.Context, name string) (runner.Program, error) {
	path := filepath.Join(p.dir, name)
	var bar *console.Bar
	if p.log != nil {
		bar = console.NewLoadBar(p.log, "  loading "+name, llm.PartBytes(path))
	}
	prog, err := runner.Open(ctx, p.dev, path)
	if err == nil && p.dev != nil && !prog.OnNPU() {
		prog.Close()
		prog, err = nil, fmt.Errorf("%s does not run on the NPU alone", name)
	}
	if bar != nil {
		if err != nil {
			bar.Failed("failed")
		} else {
			bar.Done(console.Duration(bar.Elapsed()))
		}
	}
	return prog, err
}

func (p *Pipeline) once(ctx context.Context, name string, in map[string][]float32) ([]float32, error) {
	prog, err := p.open(ctx, name)
	if err != nil {
		return nil, err
	}
	defer prog.Close()
	return prog.Run(ctx, in)
}

// Cond is a prompt's condition: the connector's rows (CapQueries x 2560) and the text's rows of
// proj_directvlm (n x hidden).
type Cond struct {
	C1 []float32
	C2 []float32
	N  int
}

// Directvlm is proj_directvlm of Ling's hidden states (TextEncoder.Encode) of n text rows: (n x
// the DiT's width).
func (p *Pipeline) Directvlm(ctx context.Context, h Hidden, n int) ([]float32, error) {
	cap, err := p.m.CapFor(n)
	if err != nil {
		return nil, err
	}
	T := cap - mil.CapQueries
	const H = 2048
	x := make([]float32, T*3*H)
	for r := range n {
		for k, i := range mil.Hidden {
			copy(x[(r*3+k)*H:(r*3+k+1)*H], h[i][r*H:(r+1)*H])
		}
	}
	y, err := p.once(ctx, p.m.Directvlm+"#"+TextFunction(T), map[string][]float32{"x": x})
	if err != nil {
		return nil, err
	}
	return y[:n*len(y)/T], nil
}

// Connector runs the connector on the learned queries' last hidden state of Ling
// (TextEncoder.EncodeImage: Queries x 2048): the DiT's first caption (Queries x 2560).
func (p *Pipeline) Connector(ctx context.Context, last []float32) ([]float32, error) {
	x := last
	err := runner.InTurn(ctx, p.connectorNames(), p.ahead, p.open, func(_ int, prog runner.Program) error {
		var err error
		x, err = prog.Run(ctx, map[string][]float32{"x": x})
		return err
	})
	return x, err
}

// LearnedQueries is mlp/'s query_tokens_dict of the 16 x 16 scale (Queries x 2048), the rows
// TextEncoder.EncodeImage runs after the prompt.
func (p *Pipeline) LearnedQueries() ([]float32, error) {
	w, err := mil.OpenWeights(p.root, 128)
	if err != nil {
		return nil, err
	}
	defer w.Close()
	v, _, err := w.Get("mlp.query_tokens_dict.16x16")
	return v, err
}

func (p *Pipeline) connectorNames() []string {
	out := make([]string, len(p.m.Connector))
	for i, n := range p.m.Connector {
		out[i] = n + "#main"
	}
	return out
}

// StepFunc, when not nil, is told each step's latents (16 x h/8 x w/8).
type StepFunc func(i int, latents []float32)

// Sigmas are Ming's pipeline's sigmas for steps steps at a picture of rows patches:
// FlowMatchEulerDiscreteScheduler with dynamic shifting by calculate_shift's mu and sigma_min 0
// (a linear grid from 1 to 0 through the exponential time shift), and the terminal 0.
func Sigmas(steps, rows int) []float64 {
	maxLen, maxShift := 4096.0, 1.15
	if rows >= 4096 {
		maxLen, maxShift = float64(rows), 1.35
	}
	m := (maxShift - 0.5) / (maxLen - 256)
	mu := math.Exp(float64(rows)*m + 0.5 - m*256)
	s := make([]float64, steps+1)
	for i := 0; i < steps; i++ {
		t := float64(float32(1 - float64(i)/float64(max(steps-1, 1)))) // np.linspace(1000, 0)/1000 in float32
		if t > 0 {
			s[i] = mu / (mu + (1/t - 1))
		}
	}
	return s
}

// Generate denoises noise (16 x h/8 x w/8, the VAE's latents times VaeScale as Ming's pipeline
// draws them) of a w x h picture under cond for steps steps (Ming's generation default 12, no
// CFG): the latents.
func (p *Pipeline) Generate(ctx context.Context, cond Cond, w, h int, noise []float32, steps int, step StepFunc) ([]float32, error) {
	t0 := time.Now()
	capRows, err := p.m.CapFor(cond.N)
	if err != nil {
		return nil, err
	}
	c, err := mil.ReadDit(p.root, w, h, capRows)
	if err != nil {
		return nil, err
	}
	capLen := mil.CapQueries + cond.N
	sig := Sigmas(steps, c.ImageRows())
	te, err := readTimeEmbed(p.root, c)
	if err != nil {
		return nil, err
	}
	mods := make([][]float32, steps)
	for i := range steps {
		mods[i] = te.mods(c, 1-sig[i])
	}
	te = nil
	// the caption once
	ccos, csin := mil.CaptionRope(c, capLen)
	kb := mil.KeyBias(c, capLen)
	c2 := make([]float32, c.TextRows()*c.Hidden)
	copy(c2, cond.C2)
	capOut, err := p.once(ctx, p.m.Cap+"#"+CapFunction(capRows), map[string][]float32{"c1": cond.C1, "c2": c2, "cos": ccos, "sin": csin, "kbias": kb})
	if err != nil {
		return nil, err
	}
	cos, sin := mil.Rope(c, capLen)
	fn := DitFunction(w, h, capRows)
	names := make([]string, len(p.m.Dit))
	for i, g := range p.m.Dit {
		names[i] = g.Name + "#" + fn
	}
	ring := runner.NewRing(names, p.ahead, p.open)
	defer ring.Close()
	lat := append([]float32(nil), noise...)
	t1 := time.Now()
	for i := range steps {
		if sig[i+1] == sig[i] {
			continue // Ming's last step, from sigma 0 to 0, changes nothing
		}
		ts := time.Now()
		x := patchify(lat, c)
		for gi, g := range p.m.Dit {
			prog, err := ring.Take(ctx, gi)
			if err != nil {
				return nil, err
			}
			in := map[string][]float32{"x": x, "cos": cos, "sin": sin, "kbias": kb, "mods": groupMods(c, mods[i], g)}
			if g.First == 0 {
				in["cap"] = capOut
			}
			x, err = prog.Run(ctx, in)
			prog.Close() // Ring.Take's: the caller closes it (held, each step's would pile up past what the Neural Engine holds)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", g.Name, err)
			}
		}
		v := unpatchify(x, c)
		dt := float32(sig[i+1] - sig[i])
		for j := range lat {
			lat[j] -= dt * v[j] // noise_pred = -output; latents + (sigma_next - sigma) noise_pred
		}
		if step != nil {
			step(i, lat)
		}
		p.logf("step %d of %d: sigma %.4f, %.2f s", i+1, steps, sig[i], time.Since(ts).Seconds())
	}
	p.logf("generated in %.1f s (the caption and the modulations %.1f s)", time.Since(t0).Seconds(), t1.Sub(t0).Seconds())
	return lat, nil
}

// groupMods is the rows of a step's modulations (every modulated block's ModsPerBlock, the noise
// refiner's first, then the layers', then the final layer's 1 + scale) that group g takes.
func groupMods(c mil.Dit, all []float32, g DitGroup) []float32 {
	E := c.Hidden
	var out []float32
	if g.First == 0 {
		out = append(out, all[:mil.ModsPerBlock*c.Refiners*E]...)
	}
	lo := (c.Refiners + g.First) * mil.ModsPerBlock * E
	out = append(out, all[lo:lo+g.Count*mil.ModsPerBlock*E]...)
	if g.First+g.Count == c.Layers {
		out = append(out, all[len(all)-E:]...)
	}
	return out
}

// patchify is the latents (16, h/8, w/8) as the DiT's patches (ImageRows, 64): (row, column) of
// 2 x 2 patches, each (dy, dx, channel).
func patchify(lat []float32, c mil.Dit) []float32 {
	C, H8, W8 := 16, c.Height/8, c.Width/8
	out := make([]float32, c.ImageRows()*c.Latent)
	for y := range c.GH() {
		for x := range c.GW() {
			r := (y*c.GW() + x) * c.Latent
			for dy := range 2 {
				for dx := range 2 {
					for ch := range C {
						out[r+(dy*2+dx)*C+ch] = lat[(ch*H8+2*y+dy)*W8+2*x+dx]
					}
				}
			}
		}
	}
	return out
}

// unpatchify is patchify's inverse.
func unpatchify(x []float32, c mil.Dit) []float32 {
	C, H8, W8 := 16, c.Height/8, c.Width/8
	out := make([]float32, C*H8*W8)
	for y := range c.GH() {
		for xx := range c.GW() {
			r := (y*c.GW() + xx) * c.Latent
			for dy := range 2 {
				for dx := range 2 {
					for ch := range C {
						out[(ch*H8+2*y+dy)*W8+2*xx+dx] = x[r+(dy*2+dx)*C+ch]
					}
				}
			}
		}
	}
	return out
}

// Decode runs the VAE's stages on latents (16 x h/8 x w/8) of a w x h picture: the RGBA image (4
// x h x w, clamped to [-1, 1]).
func (p *Pipeline) Decode(ctx context.Context, lat []float32, w, h int) ([]float32, error) {
	t0 := time.Now()
	names := make([]string, len(p.m.Vae))
	for i, s := range p.m.Vae {
		names[i] = s + "#" + SizeFunction(w, h)
	}
	ys, err := runner.Stages(ctx, names, p.ahead, p.open, [][]float32{lat}, runner.StageBudget,
		func(_ int, prog runner.Program, x []float32) ([]float32, error) {
			return prog.Run(ctx, map[string][]float32{"x": x})
		}, nil)
	if err != nil {
		return nil, err
	}
	y := ys[0]
	for i, v := range y {
		y[i] = max(-1, min(1, v))
	}
	p.logf("decoded in %.1f s", time.Since(t0).Seconds())
	return y, nil
}

// Picture is Decode's image (4 x h x w in [-1, 1]) as RGBA, its alpha the fourth channel as Ming
// draws it (transparent backgrounds when the prompt asks for them; a picture of an opaque scene
// is 0.94 to 1 there); image.RGBA holds the colors premultiplied by it.
func Picture(rgba []float32, w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	n := w * h
	unit := func(v float32) float64 { return max(0, min(1, float64(v+1)/2)) }
	for y := range h {
		for x := range w {
			i := y*w + x
			a := unit(rgba[3*n+i])
			px := func(c int) uint8 { return uint8(math.Round(255 * unit(rgba[c*n+i]) * a)) }
			img.SetRGBA(x, y, color.RGBA{px(0), px(1), px(2), uint8(math.Round(255 * a))})
		}
	}
	return img
}
