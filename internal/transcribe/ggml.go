package transcribe

import (
	"context"
	"os"
	"path/filepath"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// ggmlPrograms run a Whisper checkpoint on ggml's graphs BonsaiAI builds (internal/llm/ggmldec,
// the HTP through ggml's Hexagon backend): the encoder's graph writes the cross attention's keys
// and values, the decoder's reads them a token a call.
type ggmlPrograms struct {
	m  *ggmldec.Whisper
	l  *ggml.Lib
	be ggml.Backend
}

// GGMLFile is the model's file in a ggml-hexagon package (ggmldec.WriteWhisperGGUF's).
const GGMLFile = "model.gguf"

// LoadGGML loads the ggml-hexagon package in dir (model.gguf, config.json,
// generation_config.json) onto the HTP (BONSAIAI_DEV=ggml.device names another device), its
// tokenizer tok ("": dir's tokenizer.json).
func LoadGGML(ctx context.Context, dir, tok string) (*Transcriber, error) {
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
	path := filepath.Join(dir, GGMLFile)
	if f, err := gguf.Open(path); err == nil {
		arch := f.String("general.architecture")
		f.Close()
		if arch == ggmldec.CohereArch {
			return loadCohereGGML(dir, tok, l, be, path)
		}
	}
	m, err := ggmldec.OpenWhisper(l, be, path)
	if err != nil {
		l.Close(be)
		return nil, err
	}
	p := &ggmlPrograms{m: m, l: l, be: be}
	t, err := newTranscriber(dir, tok, m.Cfg)
	if err != nil {
		p.Close()
		return nil, err
	}
	t.p = p
	return t, nil
}

func (p *ggmlPrograms) encode(_ context.Context, mel []float32) error { return p.m.Encode(mel) }
func (p *ggmlPrograms) reset()                                        { p.m.Reset() }
func (p *ggmlPrograms) step(_ context.Context, id int32) ([]float32, error) {
	return p.m.Step(id)
}
func (p *ggmlPrograms) positions() int { return p.m.Positions() }
func (p *ggmlPrograms) pos() int       { return p.m.Pos() }
func (p *ggmlPrograms) onNPU() bool    { return p.m.EncoderSplits() <= 1 && p.m.DecoderSplits() <= 1 }

func (p *ggmlPrograms) Close() error {
	p.m.Close()
	p.l.Close(p.be)
	return nil
}

// ggmlCohere runs Cohere Transcribe 2 on ggml's graphs (ggmldec.Cohere) behind cohereProgram.
type ggmlCohere struct {
	m  *ggmldec.Cohere
	l  *ggml.Lib
	be ggml.Backend
}

// loadCohereGGML loads the ggml-hexagon package of a Cohere Transcribe checkpoint in dir
// (model.gguf, config.json, tokenizer.json) onto be.
func loadCohereGGML(dir, tok string, l *ggml.Lib, be ggml.Backend, path string) (*Transcriber, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		l.Close(be)
		return nil, err
	}
	m, err := ggmldec.OpenCohere(l, be, path)
	if err != nil {
		l.Close(be)
		return nil, err
	}
	p := &ggmlCohere{m: m, l: l, be: be}
	cm, err := newCohereModel(raw, firstNonEmpty(tok, filepath.Join(dir, "tokenizer.json")))
	if err != nil {
		p.Close()
		return nil, err
	}
	cm.p = p
	return &Transcriber{co: cm}, nil
}

func (p *ggmlCohere) frames() int { return p.m.Frames() }
func (p *ggmlCohere) encode(_ context.Context, feats []float32, valid int) error {
	return p.m.Encode(feats, valid)
}
func (p *ggmlCohere) reset() { p.m.Reset() }
func (p *ggmlCohere) step(_ context.Context, id int32) ([]float32, error) {
	return p.m.Step(id)
}
func (p *ggmlCohere) positions() int { return p.m.Positions() }
func (p *ggmlCohere) pos() int       { return p.m.Pos() }
func (p *ggmlCohere) onNPU() bool    { return p.m.EncoderSplits() <= 1 && p.m.DecoderSplits() <= 1 }

func (p *ggmlCohere) Close() error {
	p.m.Close()
	p.l.Close(p.be)
	return nil
}
