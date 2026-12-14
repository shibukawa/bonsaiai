package chat

import (
	"context"
	"fmt"
	"io"
	"path/filepath"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// PLaMo-Embedding on ggml's graphs BonsaiAI builds (ggmldec.PlamoEmbed, the HTP through ggml's
// Hexagon backend): a ggml-hexagon package of model.gguf (ggmldec.WritePlamoEmbedGGUF),
// config.json and tokenizer.model. The host pools as the programs' (meanPool).

// ggmlEmbed runs ggmldec.PlamoEmbed.
type ggmlEmbed struct {
	m  *ggmldec.PlamoEmbed
	l  *ggml.Lib
	be ggml.Backend
}

// LoadEmbedderGGML loads the ggml-hexagon package in dir onto the HTP (BONSAIAI_DEV=ggml.device
// names another device).
func LoadEmbedderGGML(ctx context.Context, dir, name string, log io.Writer) (*Embedder, error) {
	a, model, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		return nil, err
	}
	if a.Name != "plamo-bi" {
		return nil, fmt.Errorf("chat: %s is not an embedding model bonsaiai-chat runs (only PLaMo-Embedding)", a.Title)
	}
	tok, err := tokenizer.LoadSentencePiece(filepath.Join(dir, "tokenizer.model"))
	if err != nil {
		return nil, err
	}
	e, err := newEmbedder(tok, model)
	if err != nil {
		return nil, err
	}
	e.Name = name
	dn := devenv.Value("ggml.device")
	if dn == "" {
		dn = "HTP0"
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
	m, err := ggmldec.OpenPlamoEmbed(l, be, filepath.Join(dir, GGMLFile))
	if err != nil {
		l.Close(be)
		return nil, err
	}
	if m.Cfg.Hidden != model.Hidden() {
		m.Close()
		l.Close(be)
		return nil, fmt.Errorf("chat: %s: a GGUF of %d for a model of %d", dir, m.Cfg.Hidden, model.Hidden())
	}
	e.amd = &amdEmbed{ggml: &ggmlEmbed{m: m, l: l, be: be}, cur: -1}
	// the first graph (its buffers and the weights' first use on the device) here, not in the
	// first request
	if _, err := e.amd.ggml.m.Hidden([]int32{e.bos}); err != nil {
		e.Close()
		return nil, err
	}
	if log != nil {
		fmt.Fprintf(log, "ready: embeddings of %d dimensions, up to %d tokens, on ggml's graphs (%s)\n", e.Dim(), e.MaxTokens(), dn)
	}
	return e, nil
}

func (x *ggmlEmbed) run(ids []int32, skip, d int) ([]float32, error) {
	h, err := x.m.Hidden(ids)
	if err != nil {
		return nil, err
	}
	return meanPool(h, d, skip), nil
}

func (x *ggmlEmbed) close() {
	x.m.Close()
	x.l.Close(x.be)
}
