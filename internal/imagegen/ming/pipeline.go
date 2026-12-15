package ming

import (
	"context"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// Pipeline draws pictures with ConvertImage's programs: the caption's program once, the DiT's
// groups each step (each loaded for its turn, on Core AI the next one while one runs), the VAE's
// stages; the timestep's embedding and every block's modulation in float32 on the host, from
// root's transformer/.
type NEPipeline struct {
	m     *ImageManifest
	dir   string
	root  string
	dev   *bonsaiai.Device
	ahead bool
	log   io.Writer
	logf  func(string, ...any)
	// DitAhead is whether the DiT's next group loads while one runs (OpenImage: on Core AI), so
	// that two are held. Off, one group is held at a time: on an M1 the peak is 3.6 GB in place
	// of 5.0 GB (the Neural Engine's 2.45 against 3.82 GB) and a step 2.6 s longer, the group's
	// load not hidden (512 x 512: 5.4 -> 8.0 s, 1024 x 1024: 16.6 -> 19.2 s, 2026-11-30)
	DitAhead bool
	// qnn, for an export for Qualcomm's Hexagon NPU (qnn.go), names its programs: a function a
	// program, the DiT's groups over fixed rows
	qnn *QNNInfo
	// ggml, when set, runs the DiT on ggml's graphs (ggml.go, NEModel.UseGGML) in place of the
	// export's programs of it
	ggml *ditGGML
}

// OpenImage opens the export dir of ConvertImage for Ming-Image's folder root, on dev (nil: the
// CPU interpreter, which needs a Core ML export).
func OpenImage(dev *bonsaiai.Device, dir, root string, log io.Writer) (*NEPipeline, error) {
	m, err := ReadImageManifest(dir)
	if err != nil {
		return nil, err
	}
	p := &NEPipeline{m: m, dir: dir, root: root, dev: dev, log: log, logf: func(string, ...any) {}}
	if p.qnn, _, err = ReadQNNInfo(dir); err != nil {
		return nil, err
	}
	if log != nil {
		p.logf = func(f string, a ...any) { fmt.Fprintf(log, f+"\n", a...) }
	}
	if dev != nil {
		p.ahead = runner.Ahead(dev)
		p.DitAhead = p.ahead
	}
	return p, nil
}

func (p *NEPipeline) open(ctx context.Context, name string) (runner.Program, error) {
	dit := false
	if p.qnn != nil {
		var err error
		if name, dit, err = p.qnn.file(name); err != nil {
			return nil, err
		}
	}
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
	if err == nil && dit {
		var q *qnnDitProgram
		if q, err = newQNNDitProgram(prog); err != nil {
			prog.Close()
			prog, err = nil, fmt.Errorf("%s: %w", name, err)
		} else {
			prog = q
		}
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

func (p *NEPipeline) once(ctx context.Context, name string, in map[string][]float32) ([]float32, error) {
	prog, err := p.open(ctx, name)
	if err != nil {
		return nil, err
	}
	defer prog.Close()
	return prog.Run(ctx, in)
}

// Cond is a prompt's condition: the connector's rows (CapQueries x 2560) and the text's rows of
// proj_directvlm (n x hidden).
type NECond struct {
	C1 []float32
	C2 []float32
	N  int
}

// Directvlm is proj_directvlm of Ling's hidden states (TextEncoder.Encode) of n text rows: (n x
// the DiT's width).
func (p *NEPipeline) Directvlm(ctx context.Context, h Hidden, n int) ([]float32, error) {
	cap, err := p.m.CapFor(n)
	if err != nil && p.m.EditCapRows > 0 && mil.CapQueries+n <= p.m.EditCapRows {
		cap, err = p.m.EditCapRows, nil // an edit's text, its image's rows among them
	}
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
func (p *NEPipeline) Connector(ctx context.Context, last []float32) ([]float32, error) {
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
func (p *NEPipeline) LearnedQueries() ([]float32, error) {
	w, err := mil.OpenWeights(p.root, 128)
	if err != nil {
		return nil, err
	}
	defer w.Close()
	v, _, err := w.Get("mlp.query_tokens_dict.16x16")
	return v, err
}

func (p *NEPipeline) connectorNames() []string {
	out := make([]string, len(p.m.Connector))
	for i, n := range p.m.Connector {
		out[i] = n + "#main"
	}
	return out
}

// StepFunc, when not nil, is told each step's latents (16 x h/8 x w/8).
type NEStepFunc func(i int, latents []float32)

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
func (p *NEPipeline) Generate(ctx context.Context, cond NECond, w, h int, noise []float32, steps int, step NEStepFunc) ([]float32, error) {
	return p.GenerateEdit(ctx, cond, w, h, noise, nil, steps, step)
}

// GenerateEdit is Generate with an edit's reference latents ref (EncodeRef: 16 x h/8 x w/8, of
// the picture's size; nil for none): their rows follow the picture's in the DiT.
func (p *NEPipeline) GenerateEdit(ctx context.Context, cond NECond, w, h int, noise, ref []float32, steps int, step NEStepFunc) ([]float32, error) {
	t0 := time.Now()
	capRows, err := p.m.CapFor(cond.N)
	if ref != nil {
		capRows, err = p.m.EditCapRows, nil
		if mil.CapQueries+cond.N > capRows {
			err = fmt.Errorf("ming: an edit's text of %d rows, longer than its caption holds (%d)", cond.N, capRows-mil.CapQueries)
		}
		if !slices.Contains(p.m.Edits, [2]int{w, h}) {
			err = fmt.Errorf("ming: the export draws no edit at %dx%d (%v)", w, h, p.m.Edits)
		}
	}
	if err != nil {
		return nil, err
	}
	c, err := mil.ReadDit(p.root, w, h, capRows)
	if err != nil {
		return nil, err
	}
	fn := DitFunction(w, h, capRows)
	var refPatches []float32
	if ref != nil {
		c.Refs = 1
		fn = DitEditFunction(w, h)
		refPatches = patchify(ref, c)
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
	if p.ggml != nil {
		lat, err := p.generateGGML(cond, c, capLen, mods, noise, refPatches, sig, step)
		if err == nil {
			p.logf("generated in %.1f s", time.Since(t0).Seconds())
		}
		return lat, err
	}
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
	names := make([]string, len(p.m.Dit))
	for i, g := range p.m.Dit {
		names[i] = g.Name + "#" + fn
	}
	// what Ling's run left of the Go heap goes back to the system before the DiT's two groups
	// take the Neural Engine: the peak of a picture is in the DiT's steps
	debug.FreeOSMemory()
	openDit := p.open
	if p.qnn != nil {
		// the Hexagon NPU makes a context in a second or more (Core AI loads a program from its
		// cache in 20 ms): the first QNNHeldGroups groups are held for the picture's steps, the
		// others loaded each step in turn (all 11 did not fit: the ninth's context failed,
		// MEM_ALLOC)
		held := map[string]runner.Program{}
		hold := QNNHeldGroups
		if ref != nil {
			hold = QNNHeldEditGroups
		}
		openDit = func(ctx context.Context, name string) (runner.Program, error) {
			if h, ok := held[name]; ok {
				return heldProgram{h}, nil
			}
			prog, err := p.open(ctx, name)
			if err != nil || slices.Index(names, name) >= hold {
				return prog, err
			}
			held[name] = prog
			return heldProgram{prog}, nil
		}
		defer func() {
			for _, h := range held {
				h.Close()
			}
		}()
	}
	ring := runner.NewRing(names, p.DitAhead, openDit)
	defer ring.Close()
	lat := append([]float32(nil), noise...)
	t1 := time.Now()
	for i := range steps {
		if sig[i+1] == sig[i] {
			continue // Ming's last step, from sigma 0 to 0, changes nothing
		}
		ts := time.Now()
		x := append(patchify(lat, c), refPatches...)
		for gi, g := range p.m.Dit {
			prog, err := ring.Take(ctx, gi)
			if err != nil {
				return nil, err
			}
			in := map[string][]float32{"x": x, "cos": cos, "sin": sin, "mods": groupMods(c, mods[i], g)}
			if g.First == 0 {
				in["cap"] = capOut
			}
			for name := range prog.Inputs() {
				if mil.KeyBiasInput(name) { // kbias, and the later layers' own (export v4)
					in[name] = kb
				}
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
func (p *NEPipeline) Decode(ctx context.Context, lat []float32, w, h int) ([]float32, error) {
	t0 := time.Now()
	names := make([]string, len(p.m.Vae))
	for i, s := range p.m.Vae {
		names[i] = s + "#" + SizeFunction(w, h)
	}
	// one picture: the values between the stages stay fp16 in the programs' buffers (at 1024 x
	// 1024 a wide stage's output is 1.2 GB in float32)
	y, err := runner.Chain(ctx, names, p.ahead, p.open, lat)
	if err != nil {
		return nil, err
	}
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

// Vision runs the vision tower on an edit's image (square: CenterSquare first): its rows for Ling
// (InputImage, row by row over the merged grid).
func (p *NEPipeline) Vision(ctx context.Context, img image.Image) (*InputImage, error) {
	v := p.m.Vision
	if v == nil {
		return nil, fmt.Errorf("ming: the export holds no vision tower (no edits)")
	}
	px := VisionPixels(img, *v)
	if f := os.Getenv("BONSAIAI_MING_VIT_PIXELS"); f != "" { // a check: the processor's own pixels
		if b, err := os.ReadFile(f); err == nil && len(b) == 4*len(px) {
			for i := range px {
				px[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
			}
		}
	}
	cs, sn := mil.VisionRope(*v)
	order := mil.VisionOrder(*v)
	D, P := v.HeadDim(), v.PatchDim()
	x := make([]float32, len(px))
	cos, sin := make([]float32, len(cs)), make([]float32, len(sn))
	for i, src := range order {
		copy(x[i*P:(i+1)*P], px[src*P:(src+1)*P])
		copy(cos[i*D:(i+1)*D], cs[src*D:(src+1)*D])
		copy(sin[i*D:(i+1)*D], sn[src*D:(src+1)*D])
	}
	names := make([]string, len(p.m.VisionPart))
	for i, n := range p.m.VisionPart {
		names[i] = n + "#main"
	}
	dump := os.Getenv("BONSAIAI_MING_DUMP") // each program's output, for checking against the reference
	err := runner.InTurn(ctx, names, p.ahead, p.open, func(i int, prog runner.Program) error {
		var err error
		x, err = prog.Run(ctx, map[string][]float32{"x": x, "cos": cos, "sin": sin})
		if dump != "" {
			writeF32(filepath.Join(dump, fmt.Sprintf("vit%d.f32", i)), x)
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	// the merged rows are in window order: back to the units' raster order
	M := v.Merge * v.Merge
	L := v.LLM
	out := make([]float32, v.Merged()*L)
	for i := range v.Merged() {
		unit := order[i*M] / M
		copy(out[unit*L:(unit+1)*L], x[i*L:(i+1)*L])
	}
	return &InputImage{Rows: out, GH: v.GH / v.Merge, GW: v.GW / v.Merge}, nil
}

// EncodeRef runs the VAE's encoder on an edit's reference (RefPixels: 4 x h x w in [-1, 1]): its
// latents as the DiT reads them (16 x h/8 x w/8).
func (p *NEPipeline) EncodeRef(ctx context.Context, px []float32, w, h int) ([]float32, error) {
	names := make([]string, len(p.m.VaeEnc))
	for i, s := range p.m.VaeEnc {
		names[i] = s + "#" + SizeFunction(w, h)
	}
	return runner.Chain(ctx, names, p.ahead, p.open, px)
}

func writeF32(path string, v []float32) {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	os.WriteFile(path, b, 0o644)
}

// VisionCPU writes the vision tower's first n programs of root as Core ML packages into dir and
// runs them with the CPU interpreter in float32 (fp16 weights) on img, each output into
// dir/vit<i>.f32 (window order, divided by mil.VitScale): for telling the graph's errors from the
// Neural Engine's.
func VisionCPU(ctx context.Context, root, dir string, img image.Image, n int) error {
	gh, gw := VisionGrid(1024, 1024)
	v, err := mil.ReadVision(root, gh, gw)
	if err != nil {
		return err
	}
	w, err := mil.OpenWeights(root, 128)
	if err != nil {
		return err
	}
	defer w.Close()
	px := VisionPixels(img, v)
	if f := os.Getenv("BONSAIAI_MING_VIT_PIXELS"); f != "" { // the processor's own (ref_ming_image.py's pixel_values.f32)
		b, err := os.ReadFile(f)
		if err != nil {
			return err
		}
		for i := range px {
			px[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
	}
	cs, sn := mil.VisionRope(v)
	order := mil.VisionOrder(v)
	D, P := v.HeadDim(), v.PatchDim()
	x := make([]float32, len(px))
	cos, sin := make([]float32, len(cs)), make([]float32, len(sn))
	for i, src := range order {
		copy(x[i*P:(i+1)*P], px[src*P:(src+1)*P])
		copy(cos[i*D:(i+1)*D], cs[src*D:(src+1)*D])
		copy(sin[i*D:(i+1)*D], sn[src*D:(src+1)*D])
	}
	per := 8
	if s := os.Getenv("BONSAIAI_MING_VIT_PER"); s != "" {
		fmt.Sscan(s, &per)
	}
	for i, gr := range mil.VisionGroups(v, per)[:n] {
		path := filepath.Join(dir, fmt.Sprintf("vit_%02d_%d.mlpackage", gr[0], gr[1]))
		if _, err := os.Stat(path); err != nil {
			if _, err := llm.WritePart(path, mil.VisionPart(v, gr[0], gr[1]), w, llm.Options{Format: "fp16"}, nil); err != nil {
				return err
			}
		}
		prog, err := runner.Open(ctx, nil, path)
		if err != nil {
			return err
		}
		x, err = prog.Run(ctx, map[string][]float32{"x": x, "cos": cos, "sin": sin})
		prog.Close()
		if err != nil {
			return err
		}
		writeF32(filepath.Join(dir, fmt.Sprintf("vit%d.f32", i)), x)
	}
	return nil
}
