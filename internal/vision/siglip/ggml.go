package siglip

import (
	"context"
	"fmt"
	"image"
	"math"
	"path/filepath"
	"strings"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
	"github.com/shibukawa/bonsaiai/internal/vision/siglip/mil"
)

// This file runs SigLIP 2 on ggml's graphs BonsaiAI builds (internal/llm/ggmldec, the HTP through
// ggml's Hexagon backend). The Core AI versions do not hash it (model-recipes.yaml apple.code).

// FormatGGML is Export.Format of a model on ggml's graphs: a ggml-hexagon package (model.gguf of
// ggmldec.WriteSiglipGGUF, the checkpoint's config.json and tokenizer.json).
const FormatGGML = "ggml"

// GGMLLabels is the texts a call of the text tower's graph takes on ggml's graphs.
const GGMLLabels = 8

// GGMLFile is the model's file in a ggml-hexagon package.
const GGMLFile = "model.gguf"

// GGML is a SigLIP 2 on ggml's graphs: Model's Image, Texts and CachedTexts on them.
type GGML struct {
	*Model
	s   *ggmldec.Siglip
	l   *ggml.Lib
	be  ggml.Backend
	tok *tokenizer.Tokenizer
}

// OpenGGML loads the ggml-hexagon package in dir of the model name onto the HTP
// (BONSAIAI_DEV=ggml.device names another device).
func OpenGGML(ctx context.Context, dir, name string) (*GGML, error) {
	dn := devenv.Value("ggml.device")
	if dn == "" {
		dn = "HTP0"
	}
	return openGGML(ctx, dir, name, dn)
}

func openGGML(ctx context.Context, dir, name, dn string) (*GGML, error) {
	c, err := mil.ReadConfig(dir, GGMLLabels)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, fmt.Errorf("siglip: %w", err)
	}
	if dn != "CPU" {
		if err := llm.LockNPU(ctx); err != nil {
			return nil, err
		}
	}
	l, err := ggml.Load("")
	if err != nil {
		return nil, err
	}
	d, err := l.DeviceByName(dn)
	if err != nil {
		return nil, err
	}
	be, err := l.Open(d)
	if err != nil {
		return nil, err
	}
	tower := func(t mil.Tower) ggmldec.SiglipTower {
		return ggmldec.SiglipTower{Hidden: t.Hidden, Heads: t.Heads, Layers: t.Layers, Eps: float32(t.Eps)}
	}
	s, err := ggmldec.OpenSiglip(l, be, filepath.Join(dir, GGMLFile), ggmldec.SiglipConfig{
		Vision: tower(c.Vision), Text: tower(c.Text), Patches: c.Patches(), PatchIn: c.PatchIn(),
		TextLen: mil.TextLen, Labels: GGMLLabels, Projection: c.Projection, Vocab: c.Vocab,
	})
	if err != nil {
		l.Close(be)
		return nil, err
	}
	scale, bias, err := s.Logit()
	if err != nil {
		s.Close()
		l.Close(be)
		return nil, err
	}
	x := Export{Name: name, Kind: "siglip", Format: FormatGGML, Version: ExportVersion,
		LogitScale: math.Exp(scale), LogitBias: bias,
		Mean: []float32{0.5, 0.5, 0.5}, Std: []float32{0.5, 0.5, 0.5}, EOS: 1, Pad: 0, Lowercase: true,
		PatchIn: c.PatchIn(), Tokens: c.Patches(), NPatches: c.Patches(), Labels: GGMLLabels, TextLen: mil.TextLen}
	x.Config.Vision.Hidden, x.Config.Text.Hidden = c.Vision.Hidden, c.Text.Hidden
	x.Config.Image, x.Config.Patch, x.Config.Vocab, x.Config.Projection = c.Image, c.Patch, c.Vocab, c.Projection
	g := &GGML{Model: &Model{Export: x, dir: dir}, s: s, l: l, be: be, tok: tok}
	// the graphs' first calls (their buffers and the weights' first use on the device) here, not
	// in the first request
	blank := image.NewRGBA(image.Rect(0, 0, c.Image, c.Image))
	if _, err := g.Image(ctx, blank); err != nil {
		g.Close()
		return nil, err
	}
	if _, err := g.Texts(ctx, []string{""}); err != nil {
		g.Close()
		return nil, err
	}
	g.s.VisionTime, g.s.TextTime = 0, 0
	return g, nil
}

// OnNPU reports whether both towers' graphs run on the device alone.
func (g *GGML) OnNPU() bool {
	v, t := g.s.Splits()
	return v <= 1 && t <= 1
}

// Close frees the graphs and the device.
func (g *GGML) Close() error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.s != nil {
		g.s.Close()
		g.l.Close(g.be)
		g.s = nil
	}
	return nil
}

// Image is img's embedding, normalized.
func (g *GGML) Image(ctx context.Context, img image.Image) ([]float32, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	t0 := time.Now()
	in := g.PatchRows(img)
	t1 := time.Now()
	y, err := g.s.Image(in)
	if err != nil {
		return nil, fmt.Errorf("siglip: vision: %w", err)
	}
	t2 := time.Now()
	e := normalize(y)
	g.Times = [3]time.Duration{t1.Sub(t0), t2.Sub(t1), time.Since(t2)}
	return e, nil
}

// tokenIDs is Model.TokenIDs with the package's tokenizer.
func (g *GGML) tokenIDs(text string) []int32 {
	if g.Lowercase {
		text = strings.ToLower(text)
	}
	ids := g.tok.Encode(text)
	if len(ids) > g.TextLen-1 {
		ids = ids[:g.TextLen-1]
	}
	ids = append(ids, g.EOS)
	for len(ids) < g.TextLen {
		ids = append(ids, g.Pad)
	}
	return ids
}

// Texts are the embeddings of texts, normalized, Labels texts a call of the text tower's graph
// (a call's unused texts copies of its first).
func (g *GGML) Texts(ctx context.Context, texts []string) ([][]float32, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	L, N, P := g.Labels, g.TextLen, g.Config.Projection
	out := make([][]float32, 0, len(texts))
	ids := make([]int32, L*N)
	g.Times = [3]time.Duration{}
	for s := 0; s < len(texts); s += L {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		t0 := time.Now()
		n := min(L, len(texts)-s)
		for i := range n {
			copy(ids[i*N:], g.tokenIDs(texts[s+i]))
		}
		for i := n; i < L; i++ {
			copy(ids[i*N:(i+1)*N], ids[:N])
		}
		rows, err := g.s.TokenRows(ids)
		if err != nil {
			return nil, err
		}
		t1 := time.Now()
		y, err := g.s.Texts(rows)
		if err != nil {
			return nil, fmt.Errorf("siglip: text: %w", err)
		}
		t2 := time.Now()
		for i := range n {
			out = append(out, normalize(append([]float32(nil), y[i*P:(i+1)*P]...)))
		}
		g.Times[0] += t1.Sub(t0)
		g.Times[1] += t2.Sub(t1)
		g.Times[2] += time.Since(t2)
	}
	return out, nil
}

// CachedTexts is Texts kept in dir (Model.CachedTexts), apart from the other backends'.
func (g *GGML) CachedTexts(ctx context.Context, texts []string, dir string) ([][]float32, error) {
	return g.cachedTexts(ctx, g.Name+"."+FormatGGML, texts, dir, g.Texts)
}
