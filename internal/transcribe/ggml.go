package transcribe

import (
	"context"
	"path/filepath"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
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
	m, err := ggmldec.OpenWhisper(l, be, filepath.Join(dir, GGMLFile))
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
