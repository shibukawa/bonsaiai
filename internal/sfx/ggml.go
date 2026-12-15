package sfx

import (
	"context"
	"fmt"
	"path/filepath"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// This file runs the DiT and the text encoder's layers on ggml's graphs BonsaiAI builds
// (internal/llm/ggmldec, the HTP through ggml's Hexagon backend) in place of their programs
// (Paths.Blocks, Paths.Text); the context's program and the decoder's stages stay the programs. The Core AI versions do not hash it
// (model-recipes.yaml).

// GGMLFile is the DiT's file in a ggml-hexagon package (ggmldec.WriteWanGGUF's).
const GGMLFile = "model.gguf"

// GGMLDiT is the DiT on ggml's graphs (OpenGGMLDiT), for LoadGGML.
type GGMLDiT struct {
	m      *ggmldec.Wan
	l      *ggml.Lib
	be     ggml.Backend
	Device string
}

// OpenGGMLDiT loads the DiT of the ggml-hexagon package in dir onto the HTP (BONSAIAI_DEV
// ggml.device names another device).
func OpenGGMLDiT(ctx context.Context, dir string) (*GGMLDiT, error) {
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
	m, err := ggmldec.OpenWan(l, be, filepath.Join(dir, GGMLFile))
	if err != nil {
		l.Close(be)
		return nil, err
	}
	return &GGMLDiT{m: m, l: l, be: be, Device: name}, nil
}

// Close frees it.
func (d *GGMLDiT) Close() error {
	if d.m != nil {
		d.m.Close()
		d.l.Close(d.be)
		d.m = nil
	}
	return nil
}

// Run is every block and the head over in's x (the latents), ctx and mod (Timing.Mod of them
// all): the velocity, as the last group's program gives it.
func (d *GGMLDiT) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	if d.m == nil {
		return nil, fmt.Errorf("sfx: the DiT on ggml's graphs is closed")
	}
	return d.m.Velocity(in["x"], in["ctx"], in["mod"])
}

// LoadGGML is Load with the DiT on ggml's graphs d in place of the programs of its blocks, over
// frames latents (any length): the context's program and the decoder's stages are loaded the
// first time, the DiT's programs never.
func (g *Generator) LoadGGML(ctx context.Context, frames int, d *GGMLDiT, loaded func(name string, p runner.Program, took time.Duration)) error {
	if g.dit.Ctx == nil {
		open := func(path string, to *[]runner.Program) (runner.Program, error) {
			t0 := time.Now()
			pr, err := g.open(ctx, path)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", filepath.Base(path), err)
			}
			*to = append(*to, pr)
			if loaded != nil {
				loaded(filepath.Base(path), pr, time.Since(t0))
			}
			return pr, nil
		}
		if err := g.loadBase(ctx, open); err != nil {
			return err
		}
	}
	if g.ditFrames == frames {
		return nil
	}
	g.closeDiT()
	g.dit.Groups, g.dit.Sizes = []Program{d}, []int{DitLayers}
	g.ditFrames = frames
	return nil
}

// textGGML is the text encoder's layers on ggml's graphs as its one part (TextEncoder's).
type textGGML struct{ d *GGMLDiT }

func (t textGGML) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	if t.d.m == nil {
		return nil, fmt.Errorf("sfx: the text encoder on ggml's graphs is closed")
	}
	return t.d.m.Text(in["x"])
}

// EncodeGGML is Encode with the text encoder's layers on ggml's graphs (d's package holds them),
// held between prompts, in place of its programs.
func (g *Generator) EncodeGGML(prompt string, seconds float64, d *GGMLDiT) ([]float32, []int32, error) {
	e := NewTextEncoder(g.tok, g.textW, g.p.TextCfg, []Program{textGGML{d}})
	return e.Encode(context.Background(), Prompt(prompt, seconds))
}
