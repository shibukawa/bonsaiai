package chat

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/audio"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
	"github.com/shibukawa/bonsaiai/internal/vision"
)

// A model on ggml's graphs BonsaiAI builds (internal/llm/ggmldec) runs as an flmSession: the
// sequence's keys and values by position and its recurrent states (a dense Qwen3.5's Gated
// DeltaNet's, LFM3's short convolutions' windows), as AMD FastFlowLM's overlays hold them.
var (
	_ ggmlLM = (*ggmldec.Q35)(nil)
	_ ggmlLM = (*ggmldec.LFM3)(nil)
	_ ggmlLM = (*ggmldec.PLaMo3)(nil)
	_ ggmlLM = (*ggmldec.Gemma4)(nil)
	_ ggmlLM = (*ggmldec.GptOss)(nil)
	_ ggmlLM = (*ggmldec.Qwen4)(nil)
)

// mtpLM is a model of ggmldec whose multi-token prediction layer guesses drafts.
type mtpLM interface {
	HasMTP() bool
	UseMTP() error
	SetMTPDrafts(int)
}

// ggmlLM is a model of ggmldec.
type ggmlLM interface {
	flmLM
	Context() int
	HasMTP() bool
	Close()
}

// GGMLFile is the model's file in a Config.GGML folder.
const GGMLFile = "model.gguf"

// ggmlContext is the positions the cache holds unless the recipe says (qualcomm.ggml.context),
// or the model's setting ggml-context on the machine's memory (Config.GGMLContext; BONSAIAI_DEV=
// ggml.context=N over all three). The HTP session's IOVA space bounds it, not the machine's
// memory (docs/design/qualcomm-hexagon.md, "The HTP session's room"): 32 KB a position
// for FrogNano-4B's 8 attention layers, 1 GiB at 32768; 22.5 KB for LFM3-1.7B's 11, 0.7 GiB.
const ggmlContext = 32768

type ggmlModel struct {
	m  ggmlLM
	l  *ggml.Lib
	be ggml.Backend
}

// ggmlDraftGrowRows is the rows a check of the prompt's drafts starts from on ggml's models whose
// checks read more (draftGrow).
const ggmlDraftGrowRows = 8

// openGGML loads the GGUF at path onto be as its architecture's graphs, and returns the
// architecture (its chat format's: TemplateFor).
func openGGML(l *ggml.Lib, be ggml.Backend, path string, n int) (ggmlLM, string, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, "", err
	}
	arch := f.String("general.architecture")
	f.Close()
	switch arch {
	case "qwen35":
		m, err := ggmldec.OpenQ35(l, be, path, n)
		return m, arch, err
	case "lfm3":
		m, err := ggmldec.OpenLFM3(l, be, path, n)
		return m, arch, err
	case "plamo3":
		m, err := ggmldec.OpenPLaMo3(l, be, path, n)
		return m, arch, err
	case "gemma4":
		m, err := ggmldec.OpenGemma4(l, be, path, n)
		return m, arch, err
	case ggmldec.GptOssArch:
		m, err := ggmldec.OpenGptOss(l, be, path, n)
		return m, "gptoss", err // its chat format's name (TemplateFor)
	case ggmldec.Qwen4Arch:
		m, err := ggmldec.OpenQwen4(l, be, path, n)
		return m, "qwen4moe", err
	}
	return nil, "", fmt.Errorf("chat: %s: no graphs of ggml for architecture %q (internal/llm/ggmldec)", path, arch)
}

func (g *ggmlModel) Close() {
	g.m.Close()
	g.l.Close(g.be)
}

// loadGGML loads the GGUF at c.GGML (a dense Qwen3.5's converted with the merges off, an
// LFM3's, a PLaMo 3's, a Gemma 4's or a gpt-oss's) onto the HTP.
func loadGGML(ctx context.Context, c Config) (*Engine, error) {
	logf := func(format string, args ...any) {
		if c.Log != nil {
			fmt.Fprintf(c.Log, format+"\n", args...)
		}
	}
	path := filepath.Join(c.GGML, GGMLFile)
	name := cmp.Or(c.Name, filepath.Base(c.GGML))
	n := ggmlContext
	if m, ok := Lookup(name); ok {
		if g := GGMLRecipeOf(m); g != nil && g.Context > 0 {
			n = g.Context // the recipe's (qualcomm.ggml.context)
		}
	}
	if c.GGMLContext > 0 {
		n = c.GGMLContext // the model's setting ggml-context on this machine's memory
	}
	if v, err := strconv.Atoi(devenv.Value("ggml.context")); err == nil && v > 0 {
		n = v
	}
	device := cmp.Or(devenv.Value("ggml.device"), "HTP0")
	logf("loading %s onto %s (ggml's Hexagon backend, BonsaiAI's graphs)", shortPath(path), device)
	if err := llm.LockNPU(ctx); err != nil {
		return nil, err
	}
	l, err := ggml.Load("")
	if err != nil {
		return nil, err
	}
	d, err := l.DeviceByName(device)
	if err != nil {
		return nil, err
	}
	be, err := l.Open(d)
	if err != nil {
		return nil, err
	}
	m, arch, err := openGGML(l, be, path, n)
	if err != nil {
		l.Close(be)
		return nil, err
	}
	hx := &ggmlModel{m: m, l: l, be: be}
	e := &Engine{Stops: map[int32]bool{}, emb: map[int32][]float32{}, nextID: -1, log: c.Log,
		idle: c.Idle, devName: device, hx: hx}
	e.Name = name
	if e.Template, err = TemplateFor(arch); err != nil {
		e.Close()
		return nil, err
	}
	tok := cmp.Or(c.Tokenizer, filepath.Join(c.GGML, ggmlTokenizerFiles(c.GGML)[0]))
	if e.Tok, err = tokenizer.Load(tok); err != nil {
		e.Close()
		return nil, err
	}
	for _, t := range e.Template.Stops() {
		if id, ok := e.Tok.ID(t); ok {
			e.Stops[id] = true
		}
	}
	if len(c.Vision)+len(c.Audio) > 0 {
		if err := e.loadGGMLEncoders(ctx, c, m); err != nil {
			e.Close()
			return nil, err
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
	e.sess = &flmSession{m: m, context: n, media: e.vis != nil || e.aud != nil}
	if c.PromptDir != "" {
		var sizes []int64
		if fi, err := os.Stat(path); err == nil {
			sizes = append(sizes, fi.Size())
		}
		// the rows' size too: a layout of the cache (gpt-oss's sliding window layers in rings,
		// not in the rows) is not that of the entries kept before it
		dir := filepath.Join(c.PromptDir, storeKey(name, []string{path, "ggml:" + strconv.Itoa(n), "rows:" + strconv.Itoa(m.RowBytes())}, sizes))
		if e.store, err = openStore(dir); err != nil {
			logf("prompt store: %v (prompts will not be kept)", err)
			e.store = nil
		} else {
			logf("prompt store: %s, %d prompts kept", dir, len(e.store.entries))
		}
	}
	if d := e.Draft(); d > 0 && devenv.Value("ggml.drafts") != "0" {
		fs := e.sess.(*flmSession)
		how := "the prompt's"
		// the multi-token prediction layer's drafts: Qwen4's unless BONSAIAI_DEV=ggml.mtp=0, 3 of
		// them (its first draft right 91 %; a draft 8.4 ms on the CPU against a step's 54.5, but a
		// check of 4 rows 92: each row's experts are its own. 200 tokens of Go warm: 17.1-19.8
		// tokens/s with 3, 16.7-17.5 with 2, 16.6-17.5 with the prompt's drafts alone); Qwen3.5's
		// only when asked (ggml.mtp=1): on HTP0 a check of 2 rows costs
		// 1.4 steps, of 4 rows 2, and the layer's head reads the whole output layer a draft, so they
		// do not pay yet (docs/design/qualcomm-hexagon.md, M2c)
		q, ok := m.(mtpLM)
		_, qwen4 := m.(*ggmldec.Qwen4)
		if ok && q.HasMTP() && (devenv.Value("ggml.mtp") == "1" || qwen4 && devenv.Value("ggml.mtp") != "0") {
			if qwen4 {
				q.SetMTPDrafts(3)
			}
			if v, err := strconv.Atoi(devenv.Value("ggml.mtp.drafts")); err == nil {
				q.SetMTPDrafts(v)
			}
			if err := q.UseMTP(); err != nil {
				logf("no multi-token prediction drafts: %v", err)
			} else {
				// the prompt's drafts where they match, else the layer's (flmSession.draft, its gate)
				fs.drafter = true
				e.drafter = fs.draft
				how = "the multi-token prediction layer's, or the prompt's"
			}
		}
		if !fs.drafter {
			// drafts from the prompt and the answer, only those that pay: a check costs about
			// two steps on ggml-hexagon, of 8 rows as of 4 on the dense models (FP16 HMX for 5 to
			// 32 rows, ggmldec.smallRowsF32) and on FrogNano (W8A8), 32 rows a little more; a check
			// that keeps fewer more (the kept rows read again); Qwen4's checks stay at 4 (8 rows 3.3
			// steps)
			e.drafter = LookupDraft
			e.policy = newDraftPolicy()
			e.policy.cost = fs.checkCost
			// checks of ggml.draftgrow rows, of up to d drafts after one that kept all (draftGrow)
			if lo := devenv.Int("ggml.draftgrow", ggmlDraftGrowRows) - 1; lo > 0 && lo < d {
				e.policy.grow = newDraftGrow(lo, d)
			}
		}
		logf("ready: context %d tokens, up to %d tokens per call, drafts of %d checked per call (%s; %s)", e.Context(), e.sess.Q(), d, how, device)
	} else {
		logf("ready: context %d tokens, up to %d tokens per call (%s)", e.Context(), e.sess.Q(), device)
	}
	return e, nil
}

// GGMLHere reports whether ggml's graphs can run here: on Windows on Arm, ggml's libraries load
// (ggml.Load: ggml.EnvDir's in development, a release's from the zip after bonsaiaid) with the
// DSP side's catalog beside them, and BONSAIAI_DEV does not say ggml=off. A model whose recipe
// runs it on them (qualcomm.ggml) runs on QNN where they cannot: without the Visual C++ runtime
// (MSVCP140.dll), the NPU's driver (libcdsprpc.dll) or OpenCL.dll, which they link.
func GGMLHere() bool {
	if devenv.Value("ggml") == "off" {
		return false
	}
	return ggmlLoads()
}

var ggmlLoads = sync.OnceValue(func() bool {
	if runtime.GOOS != "windows" || runtime.GOARCH != "arm64" {
		return false
	}
	l, err := ggml.Load("")
	if err != nil {
		return false
	}
	_, err = os.Stat(filepath.Join(l.Dir, "libggml-htp.cat"))
	return err == nil
})

// loadGGMLEncoders loads a model's image and audio encoders as QNN's programs (c.Vision, c.Audio:
// the model's QNN package's, its config.json c.ModelConfig) beside its text model on ggml's
// graphs: their rows go into the text model for the images' and clips' ids (SetRowSource).
func (e *Engine) loadGGMLEncoders(ctx context.Context, c Config, m ggmlLM) error {
	rs, ok := m.(interface {
		SetRowSource(func(int32) ([]float32, bool))
	})
	if !ok {
		return fmt.Errorf("chat: %s's graphs take no images nor clips", e.Name)
	}
	_, model, err := llm.LoadConfig(c.ModelConfig, "")
	if err != nil {
		return err
	}
	e.model = model
	if e.dev, _, err = llm.OpenDevice(ctx, cmp.Or(c.Backend, llm.BackendQNN), c.CacheDir); err != nil {
		return err
	}
	logf := func(format string, args ...any) {
		if c.Log != nil {
			fmt.Fprintf(c.Log, format+"\n", args...)
		}
	}
	where := func(on bool) string {
		if on {
			return "all on the NPU"
		}
		return "NOT all on the NPU"
	}
	if len(c.Vision) > 0 {
		t0 := time.Now()
		if e.vis, err = vision.Load(ctx, e.dev, filepath.Dir(c.ModelConfig), c.Vision); err != nil {
			return err
		}
		logf("vision encoder for images of %v (QNN), %s, loaded in %.1fs", e.vis.Sizes(), where(e.vis.OnNPU()), time.Since(t0).Seconds())
	}
	if len(c.Audio) > 0 {
		t0 := time.Now()
		if e.aud, err = audio.Load(ctx, e.dev, filepath.Dir(c.ModelConfig), c.Audio); err != nil {
			return err
		}
		logf("audio encoder for clips of up to %.0f s (QNN), %s, loaded in %.1fs", e.aud.MaxSeconds(), where(e.aud.OnNPU()), time.Since(t0).Seconds())
	}
	rs.SetRowSource(e.imageRow)
	return nil
}
