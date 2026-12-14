package moge

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"slices"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3vl"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/vision/depth"
	dmil "github.com/shibukawa/bonsaiai/internal/vision/depth/mil"
)

// This file runs MoGe-2's encoder (its DINOv2 backbone, the projections and the scale head) on
// ggml's graphs BonsaiAI builds (internal/llm/ggmldec, the HTP through ggml's Hexagon backend), the
// neck and the heads the export's program: the Core AI versions do not hash it
// (model-recipes.yaml apple.code).

// GGMLFile is the encoder's file in a ggml-hexagon package (ggmldec.WriteMoGeGGUF's).
const GGMLFile = "model.gguf"

// EstimateGGML is Estimate with the encoder on ggml's graphs from the ggml-hexagon package in
// dir, the neck and the heads the export's program of the size (its ViT program not loaded).
func (e *Estimator) EstimateGGML(ctx context.Context, img image.Image, dir string) (*Result, error) {
	b := img.Bounds()
	ow, oh := b.Dx(), b.Dy()
	t0 := time.Now()
	w, h := e.Choose(ow, oh)
	s, err := e.useGGML(ctx, dir, w, h)
	if err != nil {
		return nil, err
	}
	tl := time.Now()
	// MoGe's encoder resizes bilinearly with antialias
	px := lfm3vl.Resize(img, s.Width, s.Height, "bilinear")
	if s.prog == nil {
		return e.Estimate(ctx, img)
	}
	return e.estimateProgram(ctx, s, px, ow, oh, t0, tl)
}

// useGGML loads size w x h: the encoder of the ggml-hexagon package in dir, the export's dense
// program; an export of IRON's graphs is Estimate's.
func (e *Estimator) useGGML(ctx context.Context, dir string, w, h int) (*sized, error) {
	if e.cur != nil && e.cur.Width == w && e.cur.Height == h {
		return e.cur, nil
	}
	if !depth.ConvertedFormat(e.Format) {
		return e.use(ctx, w, h)
	}
	if err := e.Close(); err != nil {
		return nil, err
	}
	d := filepath.Join(e.dir, fmt.Sprintf("%dx%d", w, h))
	if err := makeSize(ctx, d, &e.Export, w, h, e.Logf); err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(d, "model.json"))
	if err != nil {
		return nil, err
	}
	s := &sized{prog: &progSized{}}
	if err := json.Unmarshal(raw, &s.sizeConfig); err != nil {
		return nil, fmt.Errorf("moge: %w", err)
	}
	t0 := time.Now()
	vit, err := openGGMLVit(ctx, dir, s.Config.BaseW, s.Config.BaseH)
	if err != nil {
		return nil, err
	}
	dense, err := runner.Open(ctx, e.dev, filepath.Join(d, "dense"+depth.ProgramExt(e.Format)))
	if err != nil {
		vit.Close()
		return nil, fmt.Errorf("moge: dense: %w", err)
	}
	s.prog.vit, s.prog.dense = vit, dense
	if e.Logf != nil {
		e.Logf("moge: loaded the encoder on ggml's graphs (%s) and the neck and heads (%dx%d) in %.1f s", vit.device, w, h, time.Since(t0).Seconds())
	}
	e.cur = s
	return s, nil
}

// ggmlVit is the encoder on ggml's graphs as a runner.Program: patches in, the projected features
// (the scale head's outputs in row 0) out.
type ggmlVit struct {
	m      *ggmldec.DinoViT
	l      *ggml.Lib
	be     ggml.Backend
	device string
	tokens int
}

// openGGMLVit loads the encoder of the ggml-hexagon package in dir for a grid of bw x bh patches
// onto the HTP (BONSAIAI_DEV=ggml.device names another device).
func openGGMLVit(ctx context.Context, dir string, bw, bh int) (*ggmlVit, error) {
	path := filepath.Join(dir, GGMLFile)
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	var mc ggmldec.MoGeConfig
	err = json.Unmarshal([]byte(f.String(ggmldec.DinoArch+"."+ggmldec.MoGeConfigKey)), &mc)
	if err != nil || mc.Hidden == 0 || len(mc.OutLayers) == 0 {
		f.Close()
		return nil, fmt.Errorf("moge: %s holds no encoder's settings", path)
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
	cfg := ggmldec.DinoConfig{GH: bh, GW: bw, Hidden: mc.Hidden, Heads: mc.Heads, Layers: slices.Max(mc.OutLayers) + 1,
		OutLayers: mc.OutLayers, AltStart: -1, QKNormStart: -1, RopeStart: -1, MoGeDim: mc.Dim, MoGeScale: mc.Scale}
	m, err := ggmldec.OpenDinoViT(l, be, path, cfg, dmil.PosEmbed(pe, mc.Hidden, bh, bw))
	if err != nil {
		l.Close(be)
		return nil, err
	}
	return &ggmlVit{m: m, l: l, be: be, device: name, tokens: cfg.Tokens()}, nil
}

func (v *ggmlVit) Inputs() map[string][]int {
	return map[string][]int{"patches": {1, v.tokens, ggmldec.DinoPatchIn}}
}
func (v *ggmlVit) Output() []int               { return []int{1, v.tokens, v.m.Cfg.MoGeDim} }
func (v *ggmlVit) Metadata() map[string]string { return nil }
func (v *ggmlVit) OnNPU() bool                 { return v.m.Splits() <= 1 }

// Run is the encoder of in["patches"] (the first Tokens rows of them).
func (v *ggmlVit) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	p := in["patches"]
	n := v.tokens * ggmldec.DinoPatchIn
	if len(p) < n {
		return nil, fmt.Errorf("moge: %d patch values for %d tokens", len(p), v.tokens)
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
