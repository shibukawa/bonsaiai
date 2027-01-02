package chat

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec/overlay"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

var _ flmLM = (*flmdec.NHModel)(nil)

// loadFLMNH loads a Nemotron-H's export for AMD FastFlowLM's Qwen4 decode overlay (flmdec.F35File
// of model nemotronh: flmdec's NH) at c.IRON: its sequence the host's attention rows and Mamba-2
// states, so going back is a mark's (markTurns).
func loadFLMNH(ctx context.Context, c Config, ex flmdec.F35Export) (*Engine, error) {
	logf := func(format string, args ...any) {
		if c.Log != nil {
			fmt.Fprintf(c.Log, format+"\n", args...)
		}
	}
	name := c.Name
	if name == "" {
		name = strings.TrimSuffix(filepath.Base(c.IRON), ".amd-npu2")
	}
	logf("loading %s onto AMD's NPU (AMD FastFlowLM's Qwen4 decode overlay)", shortPath(c.IRON))
	if err := llm.LockNPU(ctx); err != nil {
		return nil, err
	}
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*Engine, error) {
		dev.Close()
		return nil, err
	}
	kr, err := dev.Kernel()
	if err != nil {
		return fail(err)
	}
	prog, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Decode})
	if err != nil {
		return fail(err)
	}
	k, err := prog.Kernel(prog.Kernels()[0])
	if err != nil {
		return fail(err)
	}
	m, err := flmdec.OpenNH(ctx, dev, k, c.IRON, nil)
	if err != nil {
		return fail(err)
	}
	// prompts in passes on the prefill overlay (BONSAIAI_DEV=flm.prompt=0: as decode steps)
	if !devenv.IsOff("flm.prompt") {
		pp, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Prefill})
		if err == nil {
			var pk *bonsaiai.Kernel
			if pk, err = pp.Kernel(pp.Kernels()[0]); err == nil {
				err = m.UsePrompt(dev, pk, 0)
			}
		}
		if err != nil {
			m.Close()
			return fail(err)
		}
	}
	e := &Engine{Stops: map[int32]bool{}, emb: map[int32][]float32{}, nextID: -1, log: c.Log, dev: dev,
		idle: c.Idle, devName: llm.DeviceName(dev), flm: &flmModel{m: m}}
	e.Name = name
	if e.Template, err = TemplateFor("nemotronh"); err != nil {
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
	if id, ok := e.Tok.ID("<|im_start|>"); ok {
		e.turnStart = id
	}
	e.turnEnd = -1
	if ids := e.Tok.Encode("\n"); len(ids) == 1 {
		e.turnEnd = ids[0]
	}
	e.markTurns = true // its recurrent states go back only to marks
	fs := &flmSession{m: m, context: ex.Context}
	e.sess = fs
	if d := e.Draft(); d > 0 {
		// the prompt's drafts (lookup), only where they pay: a check of 8 rows costs about 5 steps
		// (the rows' routed experts are each their own), so the policy drafts where they match long
		e.drafter = LookupDraft
		e.policy = newDraftPolicy()
		e.policy.cost = fs.checkCost
		logf("ready: context %d tokens, up to %d tokens per call, drafts of %d checked per call (Powered by FastFlowLM)", e.Context(), e.sess.Q(), d)
		return e, nil
	}
	logf("ready: context %d tokens, up to %d tokens per call (Powered by FastFlowLM)", e.Context(), e.sess.Q())
	return e, nil
}
