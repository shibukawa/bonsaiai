package speech

import (
	"context"
	"os"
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

// DepthFile is the depthformer's file in the package (ggmldec.WriteDepthformerGGUF's).
const DepthFile = "depth.gguf"

func (t *ggmlText) hasDepth(dir string) bool {
	_, err := os.Stat(filepath.Join(dir, DepthFile))
	return err == nil
}

// openDepth loads the package's depthformer on the text model's backend, as a runner.Program of
// the converted depthformer's inputs and output.
func (t *ggmlText) openDepth(dir string) (*ggmlDepth, error) {
	m, err := ggmldec.OpenDepthformer(t.l, t.be, filepath.Join(dir, DepthFile))
	if err != nil {
		return nil, err
	}
	return &ggmlDepth{m: m}, nil
}

// ggmlDepth is the depthformer on ggml's graphs as a runner.Program: x and h in, the logits out.
type ggmlDepth struct{ m *ggmldec.Depthformer }

func (d *ggmlDepth) Inputs() map[string][]int {
	c := d.m.Cfg
	return map[string][]int{"x": {1, c.Codebooks, c.Hidden}, "h": {1, 1, c.TextHidden}}
}
func (d *ggmlDepth) Output() []int {
	c := d.m.Cfg
	return []int{1, c.Codebooks, c.Vocab}
}
func (d *ggmlDepth) Metadata() map[string]string { return nil }
func (d *ggmlDepth) OnNPU() bool                 { return d.m.Splits() <= 1 }
func (d *ggmlDepth) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	return d.m.Pass(in["x"], in["h"])
}
func (d *ggmlDepth) Close() error { d.m.Close(); return nil }

func (t *ggmlText) Close() error {
	t.m.Close()
	t.l.Close(t.be)
	return nil
}
