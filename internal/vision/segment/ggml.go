package segment

import (
	"context"
	"fmt"
	"path/filepath"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/onnx"
)

// This file runs EfficientSAM's image encoder on ggml's graphs BonsaiAI builds
// (internal/llm/ggmldec, the HTP through ggml's Hexagon backend); the decoder stays the host's.
// The Core AI versions do not hash it (model-recipes.yaml apple.code).

// GGMLFile is the encoder's file in a ggml-hexagon package (ggmldec.WriteEfficientSAMGGUF's).
const GGMLFile = "model.gguf"

// OpenGGML loads the encoder of the ggml-hexagon package in dir onto the HTP
// (BONSAIAI_DEV=ggml.device names another device) and the decoder (its ONNX file) for the host.
func OpenGGML(ctx context.Context, dir, decoder string) (*Model, error) {
	dec, err := onnx.Load(decoder)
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
	d, err := l.DeviceByName(name)
	if err != nil {
		return nil, err
	}
	be, err := l.Open(d)
	if err != nil {
		return nil, err
	}
	m, err := ggmldec.OpenEfficientSAM(l, be, filepath.Join(dir, GGMLFile))
	if err != nil {
		l.Close(be)
		return nil, err
	}
	if m.Cfg.Grid != Grid || m.Cfg.Out != 256 {
		m.Close()
		l.Close(be)
		return nil, fmt.Errorf("segment: an encoder of a %d grid and %d channels", m.Cfg.Grid, m.Cfg.Out)
	}
	return &Model{dec: dec, prog: &ggmlEncoder{m: m, l: l, be: be, device: name}, progName: "ggml (" + name + ")"}, nil
}

// ggmlEncoder is the encoder on ggml's graphs as a runner.Program: x (3, Size, Size, in [0, 1])
// in, the embedding (1, 256, Grid, Grid) out.
type ggmlEncoder struct {
	m      *ggmldec.ESAMEncoder
	l      *ggml.Lib
	be     ggml.Backend
	device string
}

func (p *ggmlEncoder) Inputs() map[string][]int    { return map[string][]int{"x": {1, 3, Size, Size}} }
func (p *ggmlEncoder) Output() []int               { return []int{1, 256, Grid, Grid} }
func (p *ggmlEncoder) Metadata() map[string]string { return nil }
func (p *ggmlEncoder) OnNPU() bool                 { return p.m.Splits() <= 1 }

// Run normalizes x and cuts its patches (PatchRows's, in float32) for the graph.
func (p *ggmlEncoder) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	px := in["x"]
	if len(px) != 3*Size*Size {
		return nil, fmt.Errorf("segment: %d values for a picture of %d x %d", len(px), Size, Size)
	}
	rows := make([]float32, Grid*Grid*ggmldec.ESAMPatchIn)
	for gy := range Grid {
		for gx := range Grid {
			row := rows[(gy*Grid+gx)*ggmldec.ESAMPatchIn:]
			k := 0
			for c := range 3 {
				for y := range 16 {
					for x := range 16 {
						row[k] = (px[(c*Size+gy*16+y)*Size+gx*16+x] - mean[c]) / std[c]
						k++
					}
				}
			}
		}
	}
	return p.m.Embed(rows)
}

func (p *ggmlEncoder) Close() error {
	p.m.Close()
	p.l.Close(p.be)
	return nil
}
