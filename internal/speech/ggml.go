package speech

import (
	"context"
	"path/filepath"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// This file runs the speech output's text model on ggml's graphs BonsaiAI builds
// (internal/llm/ggmldec, the HTP through ggml's Hexagon backend); the depthformer and the codec
// decoder stay QNN's programs. The Core AI versions do not hash it (model-recipes.yaml apple.code).

// LoadGGML loads the model as Load does, its text model the ggml-hexagon package's at dir
// (model.gguf, LFM3-Audio-2B's text model) in place of c.Text.
func LoadGGML(ctx context.Context, c Config, dir string) (*Synth, error) { return load(ctx, c, dir) }

// ggmlTextCache is the positions the text model's cache holds: the prompt and a frame a step
// (12.5 frames a second of speech).
const ggmlTextCache = 4096

// ggmlText is the text model on ggml's graphs (textModel): rows in, the final hidden state of the
// last out (ggmldec's StepRows).
type ggmlText struct {
	m  *ggmldec.LFM3
	l  *ggml.Lib
	be ggml.Backend
	h  []float32
}

// openGGMLText loads dir's model.gguf onto the HTP (BONSAIAI_DEV=ggml.device names another device).
func openGGMLText(ctx context.Context, dir string) (*ggmlText, error) {
	if err := llm.LockNPU(ctx); err != nil {
		return nil, err
	}
	l, err := ggml.Load("")
	if err != nil {
		return nil, err
	}
	name := devenv.Value("ggml.device")
	if name == "" {
		name = "HTP0"
	}
	d, err := l.DeviceByName(name)
	if err != nil {
		return nil, err
	}
	be, err := l.Open(d)
	if err != nil {
		return nil, err
	}
	m, err := ggmldec.OpenLFM3(l, be, filepath.Join(dir, "model.gguf"), ggmlTextCache)
	if err != nil {
		l.Close(be)
		return nil, err
	}
	return &ggmlText{m: m, l: l, be: be}, nil
}

func (t *ggmlText) Reset() { t.m.Reset(); t.h = nil }
func (t *ggmlText) Q() int { return ggmldec.UBatch }
func (t *ggmlText) Step(rows [][]float32) ([]float32, error) {
	var flat []float32
	for _, r := range rows {
		flat = append(flat, r...)
	}
	h, err := t.m.StepRows(flat)
	if err != nil {
		return nil, err
	}
	t.h = h
	return h, nil
}
func (t *ggmlText) Hidden() []float32 { return t.h }
func (t *ggmlText) Pos() int          { return t.m.Pos() }
func (t *ggmlText) Cache() int        { return t.m.Context() }

func (t *ggmlText) Close() error {
	t.m.Close()
	t.l.Close(t.be)
	return nil
}
