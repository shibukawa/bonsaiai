package depth

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/vision/depth/mil"
)

// This file runs DA3's ViT on ggml's graphs BonsaiAI builds (internal/llm/ggmldec, the HTP through
// ggml's Hexagon backend), the head the export's program: the Core AI versions do not hash it
// (model-recipes.yaml apple.code).

// GGMLFile is the backbone's file in a ggml-hexagon package (ggmldec.WriteDinoGGUF's), beside
// the checkpoint's config.json.
const GGMLFile = "model.gguf"

// GGMLPrefix is DA3's backbone's prefix in its checkpoint.
const GGMLPrefix = "model.backbone.pretrained."

// EstimateGGML is Estimate with the ViT on ggml's graphs from the ggml-hexagon package in dir, the
// head the export's program of the size (its ViT program not loaded).
func (e *Estimator) EstimateGGML(ctx context.Context, img image.Image, dir string) (*Result, error) {
	b := img.Bounds()
	t0 := time.Now()
	w, h := e.Choose(b.Dx(), b.Dy())
	s, err := e.useGGML(ctx, dir, w, h)
	if err != nil {
		return nil, err
	}
	return e.estimateProgram(ctx, s, img, t0, time.Now())
}

// useGGML loads size w x h: the ViT of the ggml-hexagon package in dir, the export's head; a size
// the export does not hold (nor any source) is Estimate's.
func (e *Estimator) useGGML(ctx context.Context, dir string, w, h int) (*sized, error) {
	if e.cur != nil && e.cur.Model.Width == w && e.cur.Model.Height == h {
		return e.cur, nil
	}
	d := filepath.Join(e.dir, fmt.Sprintf("%dx%d", w, h))
	if !ConvertedFormat(e.Format) || !llm.FetchExport(ctx, d, d+".done") {
		return e.use(ctx, w, h)
	}
	if err := e.Close(); err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(d, "model.json"))
	if err != nil {
		return nil, err
	}
	s := &sized{prog: &progSized{}}
	if err := json.Unmarshal(raw, &s.Config); err != nil {
		return nil, fmt.Errorf("depth: %w", err)
	}
	t0 := time.Now()
	vit, err := openGGMLVit(ctx, dir, w, h)
	if err != nil {
		return nil, err
	}
	head, err := runner.Open(ctx, e.dev, filepath.Join(d, "head"+ProgramExt(e.Format)))
	if err != nil {
		vit.Close()
		return nil, fmt.Errorf("depth: head: %w", err)
	}
	s.prog.vit, s.prog.head = vit, head
	if e.Logf != nil {
		e.Logf("depth: loaded the ViT on ggml's graphs (%s) and the head (%dx%d) in %.1f s", vit.device, w, h, time.Since(t0).Seconds())
	}
	e.cur = s
	return s, nil
}

// ggmlVit is the ViT on ggml's graphs as a runner.Program: patches in, the features out.
type ggmlVit struct {
	m      *ggmldec.DinoViT
	l      *ggml.Lib
	be     ggml.Backend
	device string
	tokens int
}

// openGGMLVit loads the backbone of the ggml-hexagon package in dir for pictures of w x h onto
// the HTP (BONSAIAI_DEV=ggml.device names another device).
func openGGMLVit(ctx context.Context, dir string, w, h int) (*ggmlVit, error) {
	c, err := mil.ReadConfig(dir, w, h)
	if err != nil {
		return nil, err
	}
	path := filepath.Join(dir, GGMLFile)
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	pe, err := f.Float32("pos_embed")
	f.Close()
	if err != nil {
		return nil, err
	}
	name := devenv.Value("ggml.device")
	if name == "" {
		name = "HTP0"
	}
	if name != "CPU" {
		if err := llm.LockNPU(ctx); err != nil {
			return nil, err
		}
	}
	l, err := ggml.Load("")
	if err != nil {
		return nil, err
	}
	dv, err := l.DeviceByName(name)
	if err != nil {
		return nil, err
	}
	be, err := l.Open(dv)
	if err != nil {
		return nil, err
	}
	cfg := ggmldec.DinoConfig{GH: c.GH(), GW: c.GW(), Hidden: c.Hidden, Heads: c.Heads, Layers: c.Layers, OutLayers: c.OutLayers,
		AltStart: c.AltStart, QKNormStart: c.QKNormStart, RopeStart: c.RopeStart, CatToken: c.CatToken}
	m, err := ggmldec.OpenDinoViT(l, be, path, cfg, mil.PosEmbed(pe, c.Hidden, c.GH(), c.GW()))
	if err != nil {
		l.Close(be)
		return nil, err
	}
	return &ggmlVit{m: m, l: l, be: be, device: name, tokens: c.Tokens()}, nil
}

func (v *ggmlVit) Inputs() map[string][]int {
	return map[string][]int{"patches": {1, v.tokens, ggmldec.DinoPatchIn}}
}
func (v *ggmlVit) Output() []int               { return []int{1, v.tokens, 4 * v.m.FeatDim()} }
func (v *ggmlVit) Metadata() map[string]string { return nil }
func (v *ggmlVit) OnNPU() bool                 { return v.m.Splits() <= 1 }

// Run is the features of in["patches"]: the export's rows of Tokens (padded past the patches),
// the ViT's of the first Tokens of them.
func (v *ggmlVit) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	p := in["patches"]
	n := v.tokens * ggmldec.DinoPatchIn
	if len(p) < n {
		return nil, fmt.Errorf("depth: %d patch values for %d tokens", len(p), v.tokens)
	}
	return v.m.Features(p[:n])
}

func (v *ggmlVit) Close() error {
	v.m.Close()
	v.l.Close(v.be)
	return nil
}

// FormatOf is the Format of the export in dir ("" when it is none).
func FormatOf(dir string) string {
	x, err := readExport(dir)
	if err != nil {
		return ""
	}
	return x.Format
}
