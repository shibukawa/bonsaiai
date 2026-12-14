package systemone

import (
	"context"
	"path/filepath"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// ggmlModel is the d1 text model on ggml's graphs BonsaiAI builds (internal/llm/ggmldec, the
// HTP through ggml's Hexagon backend): its GGUF's weights, the embedding's and the output
// layer's rows read from the file (Config.GGML).
type ggmlModel struct {
	m  *ggmldec.LFM3
	l  *ggml.Lib
	be ggml.Backend
}

// LoadGGML loads the model as Load does, its text model the ggml-hexagon package's at dir
// (model.gguf: the embeddings' and the output layer's rows read from it, not c.Weights) in place
// of c.Packages; its encoders c.Vision and c.Audio as before. c.ModelConfig and c.Calibration
// are the package's config.json and calibration.json (or the checkpoint's).
func LoadGGML(ctx context.Context, c Config, dir string) (*Model, error) { return load(ctx, c, dir) }

// ggmlFile is the model's file in a Config.GGML folder (chat.GGMLFile).
const ggmlFile = "model.gguf"

// openGGML loads dir's model.gguf onto the HTP (BONSAIAI_DEV=ggml.device names another device).
func openGGML(ctx context.Context, dir string) (*ggmlModel, error) {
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
	// a decision's prompt is one call of ggmldec.UBatch rows at most: a cache of as many
	m, err := ggmldec.OpenLFM3(l, be, filepath.Join(dir, ggmlFile), ggmldec.UBatch)
	if err != nil {
		l.Close(be)
		return nil, err
	}
	return &ggmlModel{m: m, l: l, be: be}, nil
}

func (g *ggmlModel) Close() {
	g.m.Close()
	g.l.Close(g.be)
}
