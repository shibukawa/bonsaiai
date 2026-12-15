package anima

import (
	"context"
	"errors"
	"fmt"
	"io"
	"path/filepath"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/console"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/mapped"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// This file runs Anima's DiT on ggml's graphs BonsaiAI builds (internal/llm/ggmldec, the HTP
// through ggml's Hexagon backend) in place of the export's programs of it: the time embedding,
// the blocks and the final layer, a step one graph. The text encoder and the VAE stay the export's
// (QNN's) programs. The Core AI versions do not hash it (model-recipes.yaml apple.code).

// GGMLFile is the DiT's file in a ggml-hexagon package (ggmldec.WriteAnimaGGUF's).
const GGMLFile = "model.gguf"

// OpenGGML is OpenAt of an export for the Hexagon NPU (bonsaiai-image convert's) with the DiT on
// ggml's graphs from the ggml-hexagon package in dir; of the export the text encoder (loaded now)
// and the VAE's stages (held once the first picture loads them) run, the DiT's programs are not
// loaded.
func OpenGGML(ctx context.Context, dev *bonsaiai.Device, export, dir string, w, h int, log io.Writer) (*Pipeline, error) {
	m, err := ReadProgramManifest(export)
	if err == nil {
		err = m.At(w, h)
	}
	if err != nil {
		return nil, err
	}
	dc := DitConfig{Width: m.Width, Height: m.Height, Hidden: 2048, Layers: 28, TextDim: progHidden, TextTokens: progRows,
		LatentChannels: 16, Patch: 2, VAEScale: 8, Group: 28}
	tc := TextConfig{Rows: progRows, Hidden: progHidden, T5Vocab: 32128, QwenVocab: 151936}
	e := &progEngine{dit: dc, textRows: progRows, log: log, checkpoint: m.Dit, timeRows: max(1, m.TimeRows)}
	e.open = func(ctx context.Context, name string, show bool) (runner.Program, error) {
		var bar *console.Bar
		if show && log != nil {
			bar = console.NewLoadBar(log, "  "+name, llm.PartBytes(filepath.Join(export, name)))
		}
		p, err := openProgram(ctx, dev, export, m.Backend, name)
		if bar != nil {
			if err != nil {
				bar.Failed("failed")
			} else {
				bar.Done(console.Duration(bar.Elapsed()) + ", all on the NPU")
			}
		}
		return p, err
	}
	e.textP = &slot{name: m.Text, kind: slotText}
	for _, name := range m.Vae {
		e.vaeSlots = append(e.vaeSlots, &slot{name: name, kind: slotStage})
	}
	e.vae = m.Vae
	g := &ggmlEngine{progEngine: e}
	p := &Pipeline{dir: export, Dit: dc, Text: tc, Checkpoint: m.Dit, eng: g}
	fail := func(err error) (*Pipeline, error) {
		p.Close()
		return nil, fmt.Errorf("anima: %w", err)
	}
	if _, err := e.get(ctx, e.textP); err != nil {
		return fail(err)
	}
	if err := g.openDit(ctx, filepath.Join(dir, GGMLFile)); err != nil {
		return fail(err)
	}
	td := filepath.Join(export, "text")
	if p.qwen, err = tokenizer.Load(filepath.Join(td, "qwen_tokenizer.json")); err != nil {
		return fail(err)
	}
	if p.t5, err = tokenizer.LoadUnigram(filepath.Join(td, "t5_tokenizer.json")); err != nil {
		return fail(err)
	}
	if p.qwenFile, err = mapped.Open(filepath.Join(td, "qwen_embed.bin")); err != nil {
		return fail(err)
	}
	if p.t5File, err = mapped.Open(filepath.Join(td, "t5_embed.bin")); err != nil {
		return fail(err)
	}
	p.qwenEmbed, p.t5Embed = p.qwenFile.Bytes(), p.t5File.Bytes()
	if log != nil {
		fmt.Fprintf(log, "the DiT on ggml's graphs (%s)\n", g.device)
	}
	return p, nil
}

// ggmlEngine is a progEngine of the text encoder and the VAE with the DiT on ggml's graphs.
type ggmlEngine struct {
	*progEngine
	m      *ggmldec.Anima
	l      *ggml.Lib
	be     ggml.Backend
	device string
}

func (g *ggmlEngine) openDit(ctx context.Context, path string) error {
	name := devenv.Value("ggml.device")
	if name == "" {
		name = "HTP0"
	}
	if name != "CPU" {
		if err := llm.LockNPU(ctx); err != nil {
			return err
		}
	}
	l, err := ggml.Load("")
	if err != nil {
		return err
	}
	dv, err := l.DeviceByName(name)
	if err != nil {
		return err
	}
	be, err := l.Open(dv)
	if err != nil {
		return err
	}
	m, err := ggmldec.OpenAnima(l, be, path)
	if err != nil {
		l.Close(be)
		return err
	}
	g.m, g.l, g.be, g.device = m, l, be, name
	return nil
}

// velocity is the DiT's on ggml's graphs: a step's graph under each conditioning.
func (g *ggmlEngine) velocity(_ context.Context, patches, tproj []float32, conds [][]float32) ([][]float32, error) {
	if g.m == nil {
		return nil, errors.New("anima: the DiT on ggml's graphs is closed")
	}
	gh, gw := mil.Grid(g.dit.Width, g.dit.Height)
	out := make([][]float32, len(conds))
	for k, c := range conds {
		v, err := g.m.Step(gh, gw, patches, tproj[:ggmldec.AnimaTimeIn], c)
		if err != nil {
			return nil, err
		}
		out[k] = v
	}
	return out, nil
}

func (g *ggmlEngine) close() error {
	err := g.progEngine.closeNow()
	if g.m != nil {
		g.m.Close()
		g.l.Close(g.be)
		g.m = nil
	}
	return err
}
