// Package ming draws pictures with inclusionAI's Ming-Image-0.2-Design on AMD's NPU: its language
// model (Ling, the export of tools/amd/iron_export_lm.py bailing in text/) as the text encoder, its
// DiT and VAE (tools/amd/iron_ming_dit.py) in the same export.
//
// A picture: the prompt in Ming's chat template through Ling, hidden states 5, 12 and 20 of its
// tokens read after each chunk (iron.Model's ChunkDone); the caption graph once (the export's fixed
// connector rows and the prompt's hidden states); then each step dit_in, the noise refiner and the
// 30 blocks a bank at a time, dit_out, and an Euler step on minus the DiT's output (Ming's
// pipeline's); the VAE's stages last. Only one of the three (text model, DiT, VAE) is on the device
// at a time.
package ming

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"github.com/shibukawa/hwnpu"
	"github.com/shibukawa/hwnpu/internal/imagegen/anima"
	"github.com/shibukawa/hwnpu/internal/llm/iron"
	"github.com/shibukawa/hwnpu/internal/pixels"
	"github.com/shibukawa/hwnpu/internal/tokenizer"
	"github.com/shibukawa/hwnpu/internal/vecops"
)

// Template is Ming's chat template around a prompt (BailingMM2's apply_chat_template with
// add_generation_prompt, as Ming's image generation renders it).
const Template = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role>%s<|role_end|><role>ASSISTANT</role>"

// TextDir is the text encoder's directory in the export.
const TextDir = "text"

// HiddenLayers are the text encoder's hidden states the DiT reads (Ming's
// selected_hidden_states_layers), in the order the caption graph takes them side by side.
var HiddenLayers = []int{5, 12, 20}

// Config is the DiT's shape for a size (the blocks graph's manifest's config).
type Config struct {
	Width       int     `json:"width"`
	Height      int     `json:"height"`
	CaptionSlot int     `json:"caption_slot"`
	Connector   int     `json:"connector"`
	Hidden      int     `json:"hidden"`
	HeadDim     int     `json:"head_dim"`
	Latent      int     `json:"latent"`
	CapDim      int     `json:"cap_dim"`
	VlmDim      int     `json:"vlm_dim"`
	Axes        []int   `json:"axes"`
	Theta       float64 `json:"theta"`
	ImageRows   int     `json:"image_rows"`
	Tokens      int     `json:"tokens"`
	Refiners    int     `json:"refiners"`
	Layers      int     `json:"layers"`
	Group       int     `json:"group"`
	// Frames is the latents' frames the graphs take: 1, or 2 for an edit's (the picture's, then
	// the reference's); 0 reads as 1
	Frames int `json:"frames"`
}

// MaxText is the prompt's tokens the caption slot holds.
func (c Config) MaxText() int { return c.CaptionSlot - c.Connector }

// Model is the export's model.json.
type Model struct {
	Steps int      `json:"steps"`
	Sizes [][2]int `json:"sizes"`
	Time  struct {
		Sigmas []float64 `json:"sigmas"`
		Mods   []int     `json:"mods"`
		Final  []int     `json:"final"`
	} `json:"time"`
}

// IsIronExport reports whether dir is an export of iron_ming_dit.py with its text encoder.
func IsIronExport(dir string) bool {
	for _, p := range []string{"model.json", "time.f32", "connector.f32", "caption/manifest.json", "blocks/manifest.json",
		filepath.Join(TextDir, "manifest.json")} {
		if _, err := os.Stat(filepath.Join(dir, p)); err != nil {
			return false
		}
	}
	return true
}

// ReadModel reads dir's model.json.
func ReadModel(dir string) (Model, error) {
	var m Model
	b, err := os.ReadFile(filepath.Join(dir, "model.json"))
	if err != nil {
		return m, err
	}
	if err := json.Unmarshal(b, &m); err != nil {
		return m, fmt.Errorf("ming: model.json: %w", err)
	}
	if len(m.Time.Mods) != 4 || len(m.Time.Final) != 2 || len(m.Time.Sigmas) != m.Time.Mods[0]+1 {
		return m, fmt.Errorf("ming: model.json's time: mods %v, final %v, %d sigmas", m.Time.Mods, m.Time.Final, len(m.Time.Sigmas))
	}
	return m, nil
}

// Sizes are the sizes the export draws (model.json's).
func Sizes(dir string) [][2]int {
	m, err := ReadModel(dir)
	if err != nil {
		return nil
	}
	return m.Sizes
}

// EditSizes are the sizes the export draws edits at: those with the edit graphs and the VAE's
// encoder (the first size's in the export's top, another's in sizes/WxH).
func EditSizes(dir string) [][2]int {
	m, err := ReadModel(dir)
	if err != nil || len(m.Sizes) == 0 {
		return nil
	}
	var out [][2]int
	for i, s := range m.Sizes {
		at := dir
		if i > 0 {
			at = filepath.Join(dir, "sizes", fmt.Sprintf("%dx%d", s[0], s[1]))
		}
		whole := true
		for _, n := range editParts {
			whole = whole && fileExists(filepath.Join(at, n, "manifest.json"))
		}
		if whole {
			out = append(out, s)
		}
	}
	return out
}

// Pipeline draws pictures of one size with an export.
type Pipeline struct {
	dev        *hwnpu.Device
	dir        string
	W, H       int
	c          Config
	m          Model
	parts      map[string]string
	tok        *tokenizer.Tokenizer
	time       []float32 // time.f32
	conn       []float32 // connector.f32
	Logf       func(string, ...any)
	textLogf   func(string, ...any)
	sizeFirst  [2]int
	lastEncode time.Duration
}

// Cond is a prompt's condition: its tokens' hidden states side by side (tokens x VlmDim).
type Cond struct {
	Tokens int
	hidden []float32
}

// Open reads the export dir for pictures of w x h; the graphs load as they run.
func Open(ctx context.Context, dev *hwnpu.Device, dir string, w, h int, log io.Writer) (*Pipeline, error) {
	m, err := ReadModel(dir)
	if err != nil {
		return nil, err
	}
	if len(m.Sizes) == 0 {
		return nil, errors.New("ming: model.json names no size")
	}
	p := &Pipeline{dev: dev, dir: dir, W: w, H: h, m: m, parts: map[string]string{}, sizeFirst: m.Sizes[0],
		Logf: func(string, ...any) {}}
	if log != nil {
		p.Logf = func(f string, a ...any) { fmt.Fprintf(log, f+"\n", a...) }
	}
	p.textLogf = func(string, ...any) {}
	found := false
	for _, s := range m.Sizes {
		found = found || s == [2]int{w, h}
	}
	if !found {
		return nil, fmt.Errorf("ming: the export draws %v, not %dx%d", m.Sizes, w, h)
	}
	for _, name := range []string{"dit_in", "noise", "blocks", "dit_out", "vae"} {
		p.parts[name] = p.part(name)
	}
	if sp := p.part(ShortBlocks); fileExists(filepath.Join(dir, sp, "manifest.json")) {
		p.parts[ShortBlocks] = sp
	}
	for _, n := range editParts { // an edit's graphs: the size's own (sizes/WxH), else the first size's when it is it
		if ep := p.part(n); fileExists(filepath.Join(dir, ep, "manifest.json")) {
			if ep == n && [2]int{w, h} != p.sizeFirst {
				continue
			}
			p.parts[n] = ep
		}
	}
	if vp := p.part(VisionDir); fileExists(filepath.Join(dir, vp, "vit_blocks", "manifest.json")) && (vp != VisionDir || [2]int{w, h} == p.sizeFirst) {
		p.parts["vision"] = vp // the size's own grid (sizes/WxH/vision), else the first size's for it alone
	}
	gm, err := iron.ReadGraphManifest(filepath.Join(dir, p.parts["blocks"]))
	if err != nil {
		return nil, err
	}
	var x struct {
		Config Config `json:"config"`
	}
	if err := json.Unmarshal(gm.Meta, &x); err != nil {
		return nil, fmt.Errorf("ming: blocks: %w", err)
	}
	p.c = x.Config
	if p.c.Width != w || p.c.Height != h {
		return nil, fmt.Errorf("ming: %s is for %dx%d, not %dx%d", p.parts["blocks"], p.c.Width, p.c.Height, w, h)
	}
	if p.time, err = readF32(filepath.Join(dir, "time.f32")); err != nil {
		return nil, err
	}
	steps, nb := m.Time.Mods[0], m.Time.Mods[1]
	if want := steps*nb*4*p.c.Hidden + steps*p.c.Hidden; len(p.time) != want || nb != p.c.Refiners+p.c.Layers {
		return nil, fmt.Errorf("ming: time.f32 holds %d values for %d steps of %d blocks", len(p.time), steps, nb)
	}
	if p.conn, err = readF32(filepath.Join(dir, "connector.f32")); err != nil {
		return nil, err
	}
	if len(p.conn) != p.c.Connector*p.c.CapDim {
		return nil, fmt.Errorf("ming: connector.f32 holds %d values, not %d x %d", len(p.conn), p.c.Connector, p.c.CapDim)
	}
	if p.tok, err = tokenizer.Load(filepath.Join(dir, TextDir, "tokenizer.json")); err != nil {
		return nil, err
	}
	return p, nil
}

// part is the directory of a graph for the pipeline's size: sizes/WxH/name where the export has
// one, else the first size's (dit_in, noise and dit_out of as many padded rows).
func (p *Pipeline) part(name string) string {
	if [2]int{p.W, p.H} == p.sizeFirst {
		return name
	}
	sized := filepath.Join("sizes", fmt.Sprintf("%dx%d", p.W, p.H), name)
	if _, err := os.Stat(filepath.Join(p.dir, sized, "manifest.json")); err == nil {
		return sized
	}
	return name
}

// Close releases nothing held between calls (each part is on the device only while it runs).
func (p *Pipeline) Close() error { return nil }

// Config is the DiT's shape for the pipeline's size.
func (p *Pipeline) Config() Config { return p.c }

// Sigmas are the export's steps' sigmas (Ming's 12 steps and 0).
func (p *Pipeline) Sigmas() []float64 { return append([]float64(nil), p.m.Time.Sigmas...) }

// Tokens are the prompt's ids in Ming's chat template.
func (p *Pipeline) Tokens(prompt string) []int32 {
	return p.tok.Encode(fmt.Sprintf(Template, prompt))
}

// Encode runs the text encoder over the prompt in Ming's template and keeps the hidden states the
// DiT reads.
func (p *Pipeline) Encode(ctx context.Context, prompt string) (Cond, error) {
	return p.encode(ctx, p.Tokens(prompt), 0, nil)
}

// EncodeEdit is Encode of an edit's prompt with its reference's image tokens v (SeeImage) before
// it, as Ming's edits read them; v nil: Encode.
func (p *Pipeline) EncodeEdit(ctx context.Context, prompt string, v *Vision) (Cond, error) {
	if v == nil {
		return p.Encode(ctx, prompt)
	}
	ids, first := p.EditTokens(prompt, v)
	return p.encode(ctx, ids, first, v)
}

// encode runs the text encoder over ids, an image's tokens v from first (or none): their rows in
// place of the patch tokens' embeddings, routed by the image router (iron_bailing.py's IMAGES),
// and every row's RoPE row from Ming's 3D positions where the export takes them from the host.
func (p *Pipeline) encode(ctx context.Context, ids []int32, first int, v *Vision) (Cond, error) {
	t0 := time.Now()
	if len(ids) > p.c.MaxText() {
		return Cond{}, fmt.Errorf("ming: the prompt is %d tokens in Ming's template; the export takes up to %d", len(ids), p.c.MaxText())
	}
	m, err := iron.Open(ctx, p.dev, filepath.Join(p.dir, TextDir), p.textLogf)
	if err != nil {
		return Cond{}, fmt.Errorf("ming: text encoder: %w", err)
	}
	defer m.Close()
	E := m.Manifest.Config.HiddenSize
	if len(HiddenLayers)*E != p.c.VlmDim {
		return Cond{}, fmt.Errorf("ming: the text encoder's hidden size %d is not the DiT's %d / %d", E, p.c.VlmDim, len(HiddenLayers))
	}
	h := make([]float32, len(ids)*p.c.VlmDim)
	m.ChunkDone = func(start, rows int) error {
		for j, layer := range HiddenLayers {
			b, _, err := m.Buffer("prompt", "hwnpu_hidden"+strconv.Itoa(layer))
			if err != nil {
				return err
			}
			if len(b) < 2*rows*E {
				return fmt.Errorf("ming: hidden state %d holds %d bytes for %d rows", layer, len(b), rows)
			}
			for r := 0; r < rows; r++ {
				dst := h[(start+r)*p.c.VlmDim+j*E : (start+r)*p.c.VlmDim+(j+1)*E]
				vecops.BF16ToF32(dst, b[2*r*E:2*(r+1)*E])
			}
		}
		return nil
	}
	if err := p.imageRows(m, ids, first, v); err != nil {
		return Cond{}, err
	}
	if _, err := m.Prompt(ctx, ids, 0); err != nil {
		return Cond{}, fmt.Errorf("ming: text encoder: %w", err)
	}
	p.lastEncode = time.Since(t0)
	p.Logf("text: %d tokens in %.2f s", len(ids), p.lastEncode.Seconds())
	return Cond{Tokens: len(ids), hidden: h}, nil
}

// imageRows sets m's hooks for v's rows in ids from first: each chunk's RoPE rows (all of them,
// where the export reads them from the host) and the image's rows into the embeddings.
func (p *Pipeline) imageRows(m *iron.Model, ids []int32, first int, v *Vision) error {
	bufs := m.Buffers("prompt")
	rp, hostRope := bufs[ropeRowsBuffer]
	if v != nil && !hostRope {
		return errors.New("ming: the export's text encoder reads no image (no " + ropeRowsBuffer + ": export it again)")
	}
	if !hostRope {
		return nil
	}
	E := m.Manifest.Config.HiddenSize
	if v != nil {
		if len(v.rows) != v.GH*v.GW*E {
			return fmt.Errorf("ming: %d image values for %d x %d units of %d", len(v.rows), v.GH, v.GW, E)
		}
		n := v.GH * v.GW
		m.ImageRows = func(pos int) bool { return pos >= first && pos < first+n }
	}
	ang := ropeRows(ropePositions(len(ids), first, v))
	m.ChunkStart = func(start, rows int) error {
		if 2*rows*ropeWidth > rp.Bytes {
			return fmt.Errorf("ming: %d RoPE rows for %s of %d bytes", rows, ropeRowsBuffer, rp.Bytes)
		}
		if err := m.WriteBuffer("prompt", ropeRowsBuffer, 0, toBF16(ang[start*ropeWidth:(start+rows)*ropeWidth])); err != nil {
			return err
		}
		if v == nil {
			return nil
		}
		n := v.GH * v.GW
		a, b := max(start, first), min(start+rows, first+n)
		if a >= b {
			return nil
		}
		return m.WriteBuffer("prompt", iron.EmbedTable, 2*(a-start)*E, toBF16(v.rows[(a-first)*E:(b-first)*E]))
	}
	return nil
}

// ropeRowsBuffer is the state of a prompt chunk's RoPE rows the host writes (iron_bailing.py's
// ROPE_ROWS).
const ropeRowsBuffer = "hwnpu_rope_rows"

// Noise is Gaussian latents for seed (16 x H/8 x W/8, the VAE's latent channels first).
func (p *Pipeline) Noise(seed uint64) []float32 {
	r := rand.New(rand.NewPCG(seed, 0x6d696e67))
	out := make([]float32, 16*(p.H/8)*(p.W/8))
	for i := range out {
		out[i] = float32(r.NormFloat64())
	}
	return out
}

// StepFunc is told of each step as it ends.
type StepFunc func(i, n int, d time.Duration)

func (p *Pipeline) open(ctx context.Context, name string, swap bool) (*iron.Graph, error) {
	return iron.OpenGraphWith(ctx, p.dev, filepath.Join(p.dir, name), iron.GraphOptions{SwapVariants: swap, Barrier: true})
}

// runTimes (HWNPU_DEV-free profiling while measuring): the host's input copies, Run, and the
// output's sync and copy, summed over the calls.
var runTimes [3]time.Duration

func run(ctx context.Context, g *iron.Graph, in map[string][]byte, values map[string]int64) ([]byte, error) {
	t0 := time.Now()
	for k, v := range in {
		if err := g.SetInput(k, v); err != nil {
			return nil, fmt.Errorf("%s: %w", k, err)
		}
	}
	t1 := time.Now()
	if err := g.Run(ctx, values); err != nil {
		return nil, err
	}
	t2 := time.Now()
	outs := g.Outputs()
	b, err := g.Output(outs[len(outs)-1].Name)
	b = append([]byte(nil), b...)
	runTimes[0] += t1.Sub(t0)
	runTimes[1] += t2.Sub(t1)
	runTimes[2] += time.Since(t2)
	return b, err
}

// Generate runs the DiT's steps of sig from x (Noise's layout) under cond; the latents.
func (p *Pipeline) Generate(ctx context.Context, cond Cond, x []float32, sig []float64, step StepFunc) ([]float32, error) {
	return p.generate(ctx, cond, x, nil, sig, step)
}

// CanEdit reports whether the export draws edits at the pipeline's size: its edit graphs and the
// VAE's encoder (iron_ming_dit.py's edit part; the ~1 MP sizes).
func (p *Pipeline) CanEdit() bool {
	for _, n := range editParts {
		if _, ok := p.parts[n]; !ok {
			return false
		}
	}
	return true
}

// editParts are an edit's graphs.
var editParts = []string{"edit_dit_in", "edit_noise", "edit_blocks", "vae_enc"}

// EncodeImage is a reference's latents for an edit (16 x H/8 x W/8, Noise's layout): the picture
// stretched to the pipeline's size (antialiased bilinear, as Ming's transform_reference_images),
// RGBA with straight alpha in [-1, 1], through the VAE's encoder (its means times the scaling
// factor, as the DiT reads them).
func (p *Pipeline) EncodeImage(ctx context.Context, img image.Image) ([]float32, error) {
	if !p.CanEdit() {
		return nil, fmt.Errorf("ming: the export draws no edit at %dx%d", p.W, p.H)
	}
	W, H := p.W, p.H
	b := img.Bounds()
	rgb := pixels.ResizeRGB(pixels.RGB(img), b.Dx(), b.Dy(), W, H, "bilinear")
	alpha := make([]uint8, 3*b.Dx()*b.Dy())
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			a := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA).A
			i := 3 * (y*b.Dx() + x)
			alpha[i], alpha[i+1], alpha[i+2] = a, a, a
		}
	}
	alpha = pixels.ResizeRGB(alpha, b.Dx(), b.Dy(), W, H, "bilinear")
	px := make([]float32, 4*H*W)
	for i := 0; i < H*W; i++ {
		for k := 0; k < 3; k++ {
			px[k*H*W+i] = float32(rgb[3*i+k])/127.5 - 1
		}
		px[3*H*W+i] = float32(alpha[3*i])/127.5 - 1
	}
	enc, err := anima.OpenVAE(ctx, p.dev, filepath.Join(p.dir, p.parts["vae_enc"]))
	if err != nil {
		return nil, fmt.Errorf("ming: the VAE's encoder: %w", err)
	}
	z, err := enc.Encode(ctx, px)
	if err != nil {
		return nil, fmt.Errorf("ming: the VAE's encoder: %w", err)
	}
	if len(z) != 16*(H/8)*(W/8) {
		return nil, fmt.Errorf("ming: the encoder gave %d values for 16 x %d x %d", len(z), H/8, W/8)
	}
	return z, nil
}

// GenerateEdit is Generate of an edit: the reference's latents ref (EncodeImage) are the
// latents' second frame every step (Ming's ref_x), not noised and not stepped.
func (p *Pipeline) GenerateEdit(ctx context.Context, cond Cond, x, ref []float32, sig []float64, step StepFunc) ([]float32, error) {
	if !p.CanEdit() {
		return nil, fmt.Errorf("ming: the export draws no edit at %dx%d", p.W, p.H)
	}
	if len(ref) != len(x) {
		return nil, fmt.Errorf("ming: a reference of %d latent values for %d", len(ref), len(x))
	}
	return p.generate(ctx, cond, x, ref, sig, step)
}

func (p *Pipeline) generate(ctx context.Context, cond Cond, x, ref []float32, sig []float64, step StepFunc) ([]float32, error) {
	c := p.c
	E, N, P, L := c.Hidden, c.Tokens, c.ImageRows, c.Latent
	gw, gh := c.Width/16, c.Height/16
	Hl, Wl := 2*gh, 2*gw
	if len(x) != 16*Hl*Wl {
		return nil, fmt.Errorf("ming: %d latent values for 16 x %d x %d", len(x), Hl, Wl)
	}
	if cond.hidden == nil {
		return nil, errors.New("ming: the DiT runs without a prompt (Encode)")
	}
	x = append([]float32(nil), x...)
	nCap := c.Connector + cond.Tokens
	// ce is the image rows' shape: the picture's frame, or with a reference both frames
	ce := c
	if ref != nil {
		var err error
		if ce, err = p.configOf(p.parts["edit_dit_in"]); err != nil {
			return nil, err
		}
		if ce.Frames != 2 || ce.Width != c.Width || ce.Height != c.Height {
			return nil, fmt.Errorf("ming: %s is %d frames of %dx%d", p.parts["edit_dit_in"], ce.Frames, ce.Width, ce.Height)
		}
	}
	imgPos, capPos := ce.positions(nCap)
	// the caption, once
	h := make([]float32, c.MaxText()*c.VlmDim)
	copy(h, cond.hidden)
	cg, err := p.open(ctx, "caption", false)
	if err != nil {
		return nil, fmt.Errorf("ming: %w", err)
	}
	capRows, err := run(ctx, cg, map[string][]byte{"conn": toBF16(p.conn), "h": toBF16(h), "angles": toBF16(c.angles(capPos))},
		map[string]int64{"nk": int64(nCap)})
	cg.Close()
	if err != nil {
		return nil, fmt.Errorf("ming: caption: %w", err)
	}
	// a caption of up to ShortSlot rows runs the blocks over the short slot (blocks_c512, where the
	// export has it): its first rows of the caption's, 4608 rows at ~1 MP not 5120
	blocksPart := p.parts["blocks"]
	if sp, ok := p.parts[ShortBlocks]; ok && nCap <= ShortSlot && ref == nil {
		blocksPart = sp
		capRows = capRows[:2*ShortSlot*E]
		capPos = capPos[:ShortSlot]
	}
	names := []string{p.parts["dit_in"], p.parts["noise"], blocksPart, p.parts["dit_out"]}
	if ref != nil {
		names = []string{p.parts["edit_dit_in"], p.parts["edit_noise"], p.parts["edit_blocks"], p.parts["dit_out"]}
	}
	Ne := ce.Tokens // the image rows' patches: N, or both frames' 2 N
	gs := make([]*iron.Graph, len(names))
	defer func() {
		for _, g := range gs {
			if g != nil {
				g.Close()
			}
		}
	}()
	// The four run in turn: one device buffer, as large as the largest's bank, is every one's
	// bank (iron.GraphOptions.Buffers), each given its weights again before it runs after
	// another (Reload; the blocks' groups are read in anyway). The steps then hold one bank, not
	// four (1.74 -> about 1.1 GiB at 1024 x 1024).
	shared, err := p.sharedBank(names)
	if err != nil {
		return nil, fmt.Errorf("ming: %w", err)
	}
	defer shared.Close()
	for i, n := range names {
		o := iron.GraphOptions{SwapVariants: i == 1 || i == 2, Barrier: true, Buffers: map[string]*hwnpu.Buffer{bankKind: shared}}
		if gs[i], err = iron.OpenGraphWith(ctx, p.dev, filepath.Join(p.dir, n), o); err != nil {
			return nil, fmt.Errorf("ming: %w", err)
		}
	}
	in, noise, blocks, out := gs[0], gs[1], gs[2], gs[3]
	// reload gives g its weights again (another graph wrote the shared bank since it ran)
	reload := func(g *iron.Graph) error {
		if g.Variants() > 1 {
			g.Invalidate()
			return nil
		}
		return g.Reload()
	}
	imgAng := toBF16(c.angles(imgPos))
	jointAng := toBF16(c.angles(append(append([][3]float64{}, imgPos...), capPos...)))
	steps, nb := p.m.Time.Mods[0], p.m.Time.Mods[1]
	var tUse, tRun time.Duration
	group := func(g *iron.Graph, h []byte, first, n int, ang []byte, nk, i int) ([]byte, error) {
		for gi := 0; gi < max(g.Variants(), 1); gi++ {
			if g.Variants() > 0 {
				t := time.Now()
				if err := g.Use(gi); err != nil {
					return nil, err
				}
				tUse += time.Since(t)
			}
			m := make([]float32, 0, 4*n*E)
			for j := 0; j < n; j++ {
				o := ((i*nb + first + gi*n + j) * 4) * E
				m = append(m, p.time[o:o+4*E]...)
			}
			var err error
			t := time.Now()
			if h, err = run(ctx, g, map[string][]byte{"x": h, "mods": toBF16(m), "angles": ang}, map[string]int64{"nk": int64(nk)}); err != nil {
				return nil, err
			}
			tRun += time.Since(t)
		}
		return h, nil
	}
	v := make([]float32, len(x))
	n := len(sig) - 1
	for i := 0; i < n && i < steps; i++ {
		if sig[i+1] == sig[i] { // Ming's last step: from 0 to 0
			continue
		}
		t0 := time.Now()
		if err := reload(in); err != nil {
			return nil, fmt.Errorf("ming: step %d: %w", i, err)
		}
		rows := c.patchify(x)
		if ref != nil { // the reference's patches after the picture's, as the second frame
			rows = append(rows[:N*L], c.patchify(ref)[:N*L]...)
			rows = append(rows, make([]float32, (ce.ImageRows-2*N)*L)...)
		}
		img, err := run(ctx, in, map[string][]byte{"x": toBF16(rows)}, nil)
		if err != nil {
			return nil, fmt.Errorf("ming: step %d: dit_in: %w", i, err)
		}
		if err := reload(noise); err != nil {
			return nil, fmt.Errorf("ming: step %d: %w", i, err)
		}
		if img, err = group(noise, img, 0, c.Refiners, imgAng, Ne, i); err != nil {
			return nil, fmt.Errorf("ming: step %d: noise refiner: %w", i, err)
		}
		blocks.Invalidate()
		joint, err := group(blocks, append(img, capRows...), c.Refiners, c.Group, jointAng, Ne+nCap, i)
		if err != nil {
			return nil, fmt.Errorf("ming: step %d: blocks: %w", i, err)
		}
		fo := steps*nb*4*E + i*E
		if err := reload(out); err != nil {
			return nil, fmt.Errorf("ming: step %d: %w", i, err)
		}
		vb, err := run(ctx, out, map[string][]byte{"x": joint[:2*P*E], "scale": toBF16(p.time[fo : fo+E])}, nil)
		if err != nil {
			return nil, fmt.Errorf("ming: step %d: dit_out: %w", i, err)
		}
		c.unpatchify(fromBF16(vb[:2*N*L]), v)
		dt := float32(sig[i+1] - sig[i])
		for j := range x { // Ming's pipeline's step on minus the DiT's output
			x[j] -= dt * v[j]
		}
		if step != nil {
			step(i, n, time.Since(t0))
		}
	}
	p.Logf("the steps: banks read in %.2f s, the blocks run %.2f s (inputs %.2f s, runs %.2f s, outputs %.2f s in all calls)",
		tUse.Seconds(), tRun.Seconds(), runTimes[0].Seconds(), runTimes[1].Seconds(), runTimes[2].Seconds())
	return x, nil
}

// ShortBlocks is the blocks' graph over a caption slot of ShortSlot rows (iron_ming_dit's
// SHORT_NAME), which a prompt of up to ShortSlot - Connector tokens runs.
const (
	ShortBlocks = "blocks_c512"
	ShortSlot   = 512
)

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// configOf is the DiT's shape a graph's manifest holds.
func (p *Pipeline) configOf(part string) (Config, error) {
	gm, err := iron.ReadGraphManifest(filepath.Join(p.dir, part))
	if err != nil {
		return Config{}, err
	}
	var x struct {
		Config Config `json:"config"`
	}
	if err := json.Unmarshal(gm.Meta, &x); err != nil {
		return Config{}, fmt.Errorf("ming: %s: %w", part, err)
	}
	return x.Config, nil
}

// bankKind is the kind of the DiT's graphs' one bank (iron_graph.py's).
const bankKind = "scratch"

// sharedBank is a device buffer as large as the largest bank of the graphs names.
func (p *Pipeline) sharedBank(names []string) (*hwnpu.Buffer, error) {
	need := 4096
	for _, n := range names {
		m, err := iron.ReadGraphManifest(filepath.Join(p.dir, n))
		if err != nil {
			return nil, err
		}
		for kind, b := range m.Banks {
			if kind != bankKind {
				return nil, fmt.Errorf("%s: a bank %s besides %s", n, kind, bankKind)
			}
			need = max(need, b.Bytes)
		}
	}
	return p.dev.AllocBuffer(need)
}

// Decode runs the VAE's stages over the latents (the DiT's graphs are closed by then).
func (p *Pipeline) Decode(ctx context.Context, lat []float32, stage func(i, n int, d time.Duration)) (*image.RGBA, error) {
	vae, err := anima.OpenVAE(ctx, p.dev, filepath.Join(p.dir, p.parts["vae"]))
	if err != nil {
		return nil, fmt.Errorf("ming: vae: %w", err)
	}
	vae.Stage = stage
	img, err := vae.Decode(ctx, lat)
	if err != nil {
		return nil, fmt.Errorf("ming: vae: %w", err)
	}
	return img, nil
}

// patchify is the latents (16, Hl, Wl) as the DiT's rows (ImageRows x 64): patch (h, w) at row h gw
// + w, feature (ph 2 + pw) 16 + channel (Ming's patchify_and_embed), the pads zero.
func (c Config) patchify(lat []float32) []float32 {
	gw, gh := c.Width/16, c.Height/16
	Hl, Wl, L := 2*gh, 2*gw, c.Latent
	pt := make([]float32, c.ImageRows*L)
	for t := 0; t < c.Tokens; t++ {
		hh, ww := t/gw, t%gw
		for ph := 0; ph < 2; ph++ {
			for pw := 0; pw < 2; pw++ {
				for ch := 0; ch < 16; ch++ {
					pt[t*L+(ph*2+pw)*16+ch] = lat[(ch*Hl+2*hh+ph)*Wl+2*ww+pw]
				}
			}
		}
	}
	return pt
}

// unpatchify is patchify's inverse of the patches' rows v (Tokens x 64) into lat.
func (c Config) unpatchify(v, lat []float32) {
	gw, gh := c.Width/16, c.Height/16
	Hl, Wl, L := 2*gh, 2*gw, c.Latent
	for t := 0; t < c.Tokens; t++ {
		hh, ww := t/gw, t%gw
		for ph := 0; ph < 2; ph++ {
			for pw := 0; pw < 2; pw++ {
				for ch := 0; ch < 16; ch++ {
					lat[(ch*Hl+2*hh+ph)*Wl+2*ww+pw] = v[t*L+(ph*2+pw)*16+ch]
				}
			}
		}
	}
}

// positions are the image's rows' ids (L + 1, h, w), L the caption's caption rows rounded up to
// 32, the pads 0, and the caption slot's (1 + i, 0, 0) (iron_ming_dit's).
func (c Config) positions(caption int) (img, cap [][3]float64) {
	L := (caption + 31) / 32 * 32
	gw := c.Width / 16
	n := gw * (c.Height / 16) // a frame's patches; frame f at L + 1 + f (an edit's reference the second)
	img = make([][3]float64, c.ImageRows)
	for r := 0; r < c.Tokens; r++ {
		f, q := r/n, r%n
		img[r] = [3]float64{float64(L + 1 + f), float64(q / gw), float64(q % gw)}
	}
	cap = make([][3]float64, c.CaptionSlot)
	for i := range cap {
		cap[i] = [3]float64{float64(1 + i), 0, 0}
	}
	return img, cap
}

// angles is IRON's RoPE table (rows x head_dim, cos and sin interleaved) of positions pos: each
// axis's frequencies theta^(-2k / d) (iron_dit.rope_angles).
func (c Config) angles(pos [][3]float64) []float32 {
	var freqs []float64
	var axis []int
	for a, d := range c.Axes {
		for k := 0; k < d; k += 2 {
			freqs = append(freqs, 1/math.Pow(c.Theta, float64(k)/float64(d)))
			axis = append(axis, a)
		}
	}
	out := make([]float32, len(pos)*c.HeadDim)
	for r, q := range pos {
		for i, f := range freqs {
			a := q[axis[i]] * f
			out[r*c.HeadDim+2*i] = float32(math.Cos(a))
			out[r*c.HeadDim+2*i+1] = float32(math.Sin(a))
		}
	}
	return out
}

func readF32(path string) ([]float32, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out, nil
}

func bf16(x float32) uint16 {
	b := math.Float32bits(x)
	if b&0x7fffffff > 0x7f800000 {
		return uint16(b>>16) | 0x40
	}
	return uint16((b + 0x7fff + (b>>16)&1) >> 16)
}

func toBF16(xs []float32) []byte {
	b := make([]byte, 2*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint16(b[2*i:], bf16(x))
	}
	return b
}

func fromBF16(b []byte) []float32 {
	out := make([]float32, len(b)/2)
	vecops.BF16ToF32(out, b)
	return out
}
