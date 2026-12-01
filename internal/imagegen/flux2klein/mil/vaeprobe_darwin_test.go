//go:build darwin

package mil_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"image/png"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein/mil"
	"github.com/shibukawa/bonsaiai/internal/imagegen/fluxvae"
	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/types"
)

// TestVaeProbe runs pieces of FLUX.2 klein's decoder at 512 x 512 (the last residual block, s8,
// and the head, s9, where an M3's Neural Engine drew bands every 112 rows) as programs of their
// own, the same input each, and writes the outputs to BONSAIAI_TEST_VAEPROBE_OUT. Run it once with
// BONSAIAI_COREAI_UNITS=cpu (the reference) and once without, then with BONSAIAI_TEST_VAEPROBE_REF set
// to the CPU's folder it compares: PSNR and the rows whose error stands out.
// BONSAIAI_TEST_VAEPROBE_ROOT is the checkpoint (vae/ of black-forest-labs/FLUX.2-klein-4B).
func TestVaeProbe(t *testing.T) {
	root, out := os.Getenv("BONSAIAI_TEST_VAEPROBE_ROOT"), os.Getenv("BONSAIAI_TEST_VAEPROBE_OUT")
	if root == "" || out == "" {
		t.Skip("BONSAIAI_TEST_VAEPROBE_ROOT and BONSAIAI_TEST_VAEPROBE_OUT run it")
	}
	ref := os.Getenv("BONSAIAI_TEST_VAEPROBE_REF")
	only := os.Getenv("BONSAIAI_TEST_VAEPROBE_ONLY")
	vc, err := mil.ReadVae(root)
	if err != nil {
		t.Fatal(err)
	}
	w, err := mil.OpenWeights(root, mil.Dit{})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	ctx := context.Background()
	dev, err := coreai.Provider{}.Open(ctx, types.DeviceInfo{}, backend.Options{CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	const H, W, C = 512, 512, 128
	fv := fluxvae.Vae{Channels: vc.Channels, Layers: vc.Layers, Groups: vc.Groups, Latent: vc.Latent, Scaling: 1, PostQuant: true, Quant: vc.Quant}
	stages := fluxvae.VaeStages(fv, W, H)
	s8, s9 := len(stages)-2, len(stages)-1
	res := "vae.decoder.up_blocks.3.resnets.2"
	opts := llm.Options{Backend: llm.BackendCoreAI, Format: "fp16"}
	piece := func(name string, body func(g *milpart.Graph, x *mlpackage.Var) *mlpackage.Var) *milpart.Part {
		return &milpart.Part{Name: name, Model: "probe", Body: func(g *milpart.Graph) {
			g.Output(body(g, g.Input("x", 1, C, H, W)))
		}}
	}
	conv := func(g *milpart.Graph, x *mlpackage.Var, path string, cout int) *mlpackage.Var {
		return g.Conv2D(x, path, g.Get(path+".weight", cout, x.Shape[1], 3, 3), g.Get(path+".bias", cout), cout, 3, 1)
	}
	type variant struct {
		name  string
		write func(path string) (string, error) // the program, its function to run
	}
	one := func(p *milpart.Part) func(string) (string, error) {
		return func(path string) (string, error) {
			_, err := llm.WritePart(path, p, w, opts, nil)
			return path, err
		}
	}
	variants := []variant{
		{"s8", one(fluxvae.VaeProgram(fv, W, H, s8))},
		{"s9", one(fluxvae.VaeProgram(fv, W, H, s9))},
		{"gn", one(piece("gn", func(g *milpart.Graph, x *mlpackage.Var) *mlpackage.Var {
			return fluxvae.GroupNorm(g, x, res+".norm1", vc.Groups, 1e-6)
		}))},
		{"gnsilu", one(piece("gnsilu", func(g *milpart.Graph, x *mlpackage.Var) *mlpackage.Var {
			return g.SiLU(fluxvae.GroupNorm(g, x, res+".norm1", vc.Groups, 1e-6))
		}))},
		{"conv", one(piece("conv", func(g *milpart.Graph, x *mlpackage.Var) *mlpackage.Var {
			return conv(g, x, res+".conv1", C)
		}))},
		{"headconv", one(piece("headconv", func(g *milpart.Graph, x *mlpackage.Var) *mlpackage.Var {
			return conv(g, x, "vae.decoder.conv_out", 3)
		}))},
		// s8 and s9 as the export has them: a function per size of models.yaml's eight
		{"s8x8", multi(fv, s8, w, opts)},
		{"s9x8", multi(fv, s9, w, opts)},
	}
	// the input: smooth random activations of a residual block's size (std 30)
	rng := rand.New(rand.NewSource(11))
	in := make([]float32, C*H*W)
	for c := 0; c < C; c++ {
		base, amp := rng.NormFloat64()*5, 10+rng.Float64()*30
		for y := 0; y < H; y++ {
			for x := 0; x < W; x++ {
				in[(c*H+y)*W+x] = float32(base + amp*math.Sin(float64(x)*0.05+float64(c))*math.Cos(float64(y)*0.04+float64(c)*0.3) + rng.NormFloat64()*3)
			}
		}
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	for _, v := range variants {
		if only != "" && only != v.name {
			continue
		}
		path, err := v.write(filepath.Join(dir, v.name+".aimodel"))
		if err != nil {
			t.Fatalf("%s: %v", v.name, err)
		}
		ys, err := run(ctx, dev, path, in)
		if err != nil {
			t.Errorf("%s: %v", v.name, err)
			continue
		}
		f := filepath.Join(out, v.name+".f32")
		if err := os.WriteFile(f, f32bytes(ys), 0o644); err != nil {
			t.Fatal(err)
		}
		if ref == "" {
			t.Logf("%s: %d values written", v.name, len(ys))
			continue
		}
		b, err := os.ReadFile(filepath.Join(ref, v.name+".f32"))
		if err != nil {
			t.Errorf("%s: %v", v.name, err)
			continue
		}
		r := bytesf32(b)
		t.Logf("%s: %s", v.name, compare(ys, r, H, W))
	}
}

// multi is stage i of the decoder as an export writes it: a program with a function for each of
// models.yaml's eight sizes (llm.WriteAIFunctions), the 512 x 512 one run.
func multi(fv fluxvae.Vae, i int, w llm.Weights, opts llm.Options) func(string) (string, error) {
	return func(path string) (string, error) {
		sizes := [][2]int{{1024, 1024}, {512, 512}, {768, 1152}, {768, 1024}, {704, 1280}, {1152, 768}, {1024, 768}, {1280, 704}}
		var fns []llm.AIFunction
		for _, s := range sizes {
			fns = append(fns, llm.AIFunction{Name: fmt.Sprintf("s%dx%d", s[0], s[1]), Model: fluxvae.VaeProgram(fv, s[0], s[1], i), Options: opts})
		}
		if _, err := llm.WriteAIFunctions(path, w, fns); err != nil {
			return "", err
		}
		return path + "#s512x512", nil
	}
}

func run(ctx context.Context, dev backend.Device, path string, in []float32) ([]float32, error) {
	g, err := dev.Compile(ctx, types.GraphSource{Path: path})
	if err != nil {
		return nil, err
	}
	defer g.Close()
	req, err := g.NewRequest()
	if err != nil {
		return nil, err
	}
	var out backend.Buffer
	var outLen int
	for _, a := range g.Args() {
		buf, err := dev.AllocBuffer(a.Bytes, 0)
		if err != nil {
			return nil, err
		}
		defer buf.Close()
		req.Bind(a.Index, buf)
		if a.Kind == types.ArgInput {
			for i, v := range in {
				binary.LittleEndian.PutUint16(buf.Bytes()[2*i:], mlpackage.Float16Bits(v))
			}
		} else {
			out, outLen = buf, a.Bytes/2
		}
	}
	f, err := req.Submit()
	if err == nil {
		err = f.Wait(ctx)
	}
	if err != nil {
		return nil, err
	}
	ys := make([]float32, outLen)
	for i := range ys {
		ys[i] = mlpackage.Float16Value(binary.LittleEndian.Uint16(out.Bytes()[2*i:]))
	}
	return ys, nil
}

// compare is y against the reference r (C, H, W): PSNR over r's peak and the rows whose error's
// RMS is over 20 times the median row's.
func compare(y, r []float32, H, W int) string {
	if len(y) != len(r) {
		return fmt.Sprintf("%d values against %d", len(y), len(r))
	}
	c := len(r) / (H * W)
	rows := make([]float64, H)
	var se, peak float64
	for i := range r {
		e := float64(y[i] - r[i])
		se += e * e
		peak = max(peak, math.Abs(float64(r[i])))
		rows[(i/W)%H] += e * e
	}
	for i := range rows {
		rows[i] = math.Sqrt(rows[i] / float64(c*W))
	}
	s := append([]float64(nil), rows...)
	sort.Float64s(s)
	med := s[len(s)/2]
	var bad []int
	for i, v := range rows {
		if v > 20*med+1e-6 {
			bad = append(bad, i)
		}
	}
	if len(bad) > 12 {
		bad = append(bad[:12], -1)
	}
	return fmt.Sprintf("psnr %.1f dB, row rms median %.3g max %.3g, rows off %v", 10*math.Log10(peak*peak/(se/float64(len(r)))), med, s[len(s)-1], bad)
}

func f32bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

func bytesf32(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

// TestVaeChain runs a real picture (BONSAIAI_TEST_VAEPROBE_IMAGE, a PNG, scaled to 512 x 512) through
// FLUX.2 klein's encoder and decoder at 512 x 512, each stage a program of the export's form (a
// function per size). With BONSAIAI_DEV=coreai.units=cpu it writes every decoder stage's input and
// output to BONSAIAI_TEST_VAEPROBE_OUT (the reference); without, it runs each decoder stage from the
// reference's input (BONSAIAI_TEST_VAEPROBE_REF) and compares its output with the reference's.
func TestVaeChain(t *testing.T) {
	root, out, img := os.Getenv("BONSAIAI_TEST_VAEPROBE_ROOT"), os.Getenv("BONSAIAI_TEST_VAEPROBE_OUT"), os.Getenv("BONSAIAI_TEST_VAEPROBE_IMAGE")
	if root == "" || out == "" {
		t.Skip("BONSAIAI_TEST_VAEPROBE_ROOT and BONSAIAI_TEST_VAEPROBE_OUT run it")
	}
	ref := os.Getenv("BONSAIAI_TEST_VAEPROBE_REF")
	vc, err := mil.ReadVae(root)
	if err != nil {
		t.Fatal(err)
	}
	w, err := mil.OpenWeights(root, mil.Dit{})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	ctx := context.Background()
	dev, err := coreai.Provider{}.Open(ctx, types.DeviceInfo{}, backend.Options{CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	const S = 512
	fv := fluxvae.Vae{Channels: vc.Channels, Layers: vc.Layers, Groups: vc.Groups, Latent: vc.Latent, Scaling: 1, PostQuant: true, Quant: vc.Quant}
	opts := llm.Options{Backend: llm.BackendCoreAI, Format: "fp16"}
	dir := t.TempDir()
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	stage := func(name string, prog func(w, h int) *milpart.Part) string {
		sizes := [][2]int{{1024, 1024}, {512, 512}, {768, 1152}, {768, 1024}, {704, 1280}, {1152, 768}, {1024, 768}, {1280, 704}}
		var fns []llm.AIFunction
		for _, s := range sizes {
			fns = append(fns, llm.AIFunction{Name: fmt.Sprintf("s%dx%d", s[0], s[1]), Model: prog(s[0], s[1]), Options: opts})
		}
		path := filepath.Join(dir, name+".aimodel")
		if _, err := llm.WriteAIFunctions(path, w, fns); err != nil {
			t.Fatal(err)
		}
		return path + "#s512x512"
	}
	nDec := len(fluxvae.VaeStages(fv, S, S))
	if ref == "" {
		// the reference: the picture through the encoder, then each decoder stage
		if img == "" {
			t.Fatal("BONSAIAI_TEST_VAEPROBE_IMAGE: the picture to encode")
		}
		x, err := picture512(img)
		if err != nil {
			t.Fatal(err)
		}
		for i := range fluxvae.VaeEncStages(fv, S, S) {
			if x, err = run(ctx, dev, stage(fmt.Sprintf("enc_s%d", i), func(w, h int) *milpart.Part { return fluxvae.VaeEncProgram(fv, w, h, i) }), x); err != nil {
				t.Fatalf("enc s%d: %v", i, err)
			}
		}
		for i := 0; i < nDec; i++ {
			os.WriteFile(filepath.Join(out, fmt.Sprintf("in%d.f32", i)), f32bytes(x), 0o644)
			if x, err = run(ctx, dev, stage(fmt.Sprintf("s%d", i), func(w, h int) *milpart.Part { return fluxvae.VaeProgram(fv, w, h, i) }), x); err != nil {
				t.Fatalf("s%d: %v", i, err)
			}
			os.WriteFile(filepath.Join(out, fmt.Sprintf("out%d.f32", i)), f32bytes(x), 0o644)
			t.Logf("s%d: %d values", i, len(x))
		}
		return
	}
	for i := 0; i < nDec; i++ {
		b, err := os.ReadFile(filepath.Join(ref, fmt.Sprintf("in%d.f32", i)))
		if err != nil {
			t.Fatal(err)
		}
		y, err := run(ctx, dev, stage(fmt.Sprintf("s%d", i), func(w, h int) *milpart.Part { return fluxvae.VaeProgram(fv, w, h, i) }), bytesf32(b))
		if err != nil {
			t.Errorf("s%d: %v", i, err)
			continue
		}
		os.WriteFile(filepath.Join(out, fmt.Sprintf("out%d.f32", i)), f32bytes(y), 0o644)
		rb, err := os.ReadFile(filepath.Join(ref, fmt.Sprintf("out%d.f32", i)))
		if err != nil {
			t.Fatal(err)
		}
		st := fluxvae.VaeStages(fv, S, S)[i]
		h := st.H
		if i+1 < nDec {
			h = fluxvae.VaeStages(fv, S, S)[i+1].H
		} else {
			h = S
		}
		t.Logf("s%d: %s", i, compare(y, bytesf32(rb), h, h))
	}
}

// picture512 is a PNG scaled (nearest) to 512 x 512, channels first, in [-1, 1].
func picture512(path string) ([]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	im, err := png.Decode(f)
	if err != nil {
		return nil, err
	}
	b := im.Bounds()
	const S = 512
	out := make([]float32, 3*S*S)
	for y := 0; y < S; y++ {
		for x := 0; x < S; x++ {
			r, g, bl, _ := im.At(b.Min.X+x*b.Dx()/S, b.Min.Y+y*b.Dy()/S).RGBA()
			for c, v := range []uint32{r, g, bl} {
				out[(c*S+y)*S+x] = float32(v)/65535*2 - 1
			}
		}
	}
	return out, nil
}
