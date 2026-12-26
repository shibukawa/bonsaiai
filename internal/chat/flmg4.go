package chat

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// g4LM is a Gemma 4 E4B on AMD FastFlowLM's Gemma 4 overlays (flmdec's G4) as flmSession's model:
// its state the device's keys and values by position, so going back is setting the position.
type g4LM struct{ *flmdec.G4 }

func (m g4LM) Step(ctx context.Context, token int32) ([]float32, error) {
	return m.G4.Step(ctx, token, nil)
}

var _ flmLM = g4LM{}

// loadFLMG4 loads a Gemma 4 E4B's export for AMD FastFlowLM's Gemma 4 overlays (flmdec.F35File of
// model gemma4) at c.IRON.
func loadFLMG4(ctx context.Context, c Config, ex flmdec.F35Export) (*Engine, error) {
	logf := func(format string, args ...any) {
		if c.Log != nil {
			fmt.Fprintf(c.Log, format+"\n", args...)
		}
	}
	name := c.Name
	if name == "" {
		name = strings.TrimSuffix(filepath.Base(c.IRON), ".amd-npu2")
	}
	logf("loading %s onto AMD's NPU (AMD FastFlowLM's Gemma 4 overlays)", shortPath(c.IRON))
	if err := llm.LockNPU(ctx); err != nil {
		return nil, err
	}
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		return nil, err
	}
	m, err := flmdec.OpenG4(ctx, dev, c.IRON, "", 0, 0)
	if err != nil {
		dev.Close()
		return nil, err
	}
	e := &Engine{Stops: map[int32]bool{}, emb: map[int32][]float32{}, nextID: -1, log: c.Log, dev: dev,
		idle: c.Idle, devName: llm.DeviceName(dev), flm: &flmModel{m: m}}
	e.Name = name
	if e.Template, err = TemplateFor("gemma4"); err != nil {
		e.Close()
		return nil, err
	}
	tok := c.Tokenizer
	if tok == "" {
		tok = filepath.Join(c.IRON, "tokenizer.json")
	}
	if e.Tok, err = tokenizer.Load(tok); err != nil {
		e.Close()
		return nil, err
	}
	for _, t := range e.Template.Stops() {
		if id, ok := e.Tok.ID(t); ok {
			e.Stops[id] = true
		}
	}
	e.turnStart = -1
	if id, ok := e.Tok.ID("<|turn>"); ok {
		e.turnStart = id
	}
	e.turnEnd = -1
	if ids := e.Tok.Encode("\n"); len(ids) == 1 {
		e.turnEnd = ids[0]
	}
	e.sess = &flmSession{m: g4LM{m}, context: ex.Context}
	logf("ready: context %d tokens, up to %d tokens per call (Powered by FastFlowLM)", e.Context(), e.sess.Q())
	return e, nil
}
