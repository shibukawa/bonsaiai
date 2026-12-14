package engine

import (
	"context"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/ai/speech"
	"github.com/shibukawa/bonsaiai/ai/speech/internal/bridge"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/chain"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"github.com/shibukawa/bonsaiai/internal/syncx"
	"github.com/shibukawa/bonsaiai/internal/transcribe"
)

// prepareTranscribe is the transcription role's Prepare.
func prepareTranscribe(e airole.PrepareEnv) (f airole.Files, err error) {
	cpu := e.NPU.CPU(e.Model)
	if dir := first(e.Model.Programs["iron"]); dir != "" {
		if !transcribe.IsIronExport(dir) {
			return f, fmt.Errorf("%s is not an export of tools/amd/iron_whisper.py nor of iron_cohere_asr.py", dir)
		}
		f.Set("iron", dir)
		return f, nil
	}
	if e.NPU.AMD() && !cpu {
		// AMD's NPU runs the graphs of tools/amd/iron_whisper.py, or of iron_cohere_asr.py for
		// Cohere Transcribe (its recipe's script: transcribe.AMDToolOf)
		dir, err := transcribe.PrepareAMD(e.Ctx, e.Base, e.Log)
		if err != nil {
			return f, err
		}
		iron.ShareExport(dir, logf(e.Log))
		f.Set("iron", dir)
		return f, nil
	}
	if e.NPU.Vendor == "qualcomm" && !cpu && chat.GGMLRecipeOf(e.Base) != nil && chat.GGMLHere() {
		// a model its recipe runs on ggml's graphs on the HTP (qualcomm.ggml): its ggml-hexagon
		// package (model.gguf, its config, generation config and tokenizer); else QNN's below
		if dir, ok := chat.GGMLPackageOf(e.Ctx, e.Base, e.Log); ok {
			f.Set("ggml", dir)
			f.SetValue("name", e.Base.Name)
			f.SetValue("backend", llm.BackendQNN)
			f.SetValue("recipe", chat.RecipeFingerprint(e.Base.Name, llm.BackendQNN)) // chat.GGMLRecordUsable
			return f, nil
		}
		logf(e.Log)("%s: no package for ggml's graphs on the HTP here or in the sources: its QNN packages", e.Base.Name)
	}
	backend := e.NPU.Format
	if cpu {
		backend = llm.BackendCoreML // what the CPU interpreter runs
	}
	c, err := transcribe.Prepare(e.Ctx, transcribe.Setup{Name: e.Model.Name, Dir: e.Dir, Repo: e.Model.Source(), Format: e.Model.Settings["format"], Backend: backend, Log: e.Log})
	if err != nil {
		return f, err
	}
	f.Set("dir", c.Dir)
	f.Set("tokenizer", c.Tokenizer)
	f.Set("encoder", c.Encoder)
	f.Set("cross", c.Cross)
	f.Set("decoder", c.Decoder)
	f.Set("weights", c.Weights)
	f.SetValue("name", e.Base.Name) // chat.GGMLRecordUsable
	return f, nil
}

// loadTranscribe is the transcription role's Load.
func loadTranscribe(ctx context.Context, f airole.Files, e airole.LoadEnv) (io.Closer, error) {
	var (
		dev *bonsaiai.Device
		t   *transcribe.Transcriber
		err error
	)
	cpu := e.NPU.CPU(e.Def)
	// a load bar for each program (its first load compiles it), by which ai.Plan shows its parts
	ctx = chain.WithLoadBars(ctx, e.Log)
	if dir := f.Path("iron"); dir != "" {
		if dev, err = bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD)); err != nil {
			return nil, err
		}
		t, err = transcribe.LoadIron(ctx, dev, dir)
	} else if dir := f.Path("ggml"); dir != "" {
		t, err = transcribe.LoadGGML(ctx, dir, "")
	} else {
		if !cpu {
			if dev, _, err = llm.OpenDevice(ctx, e.NPU.Device, e.Cache, llm.AudioOptions(e.NPU.Device)...); err != nil {
				return nil, err
			}
		}
		t, err = transcribe.Load(ctx, dev, transcribe.Config{Dir: f.Path("dir"), Tokenizer: f.Path("tokenizer"), Encoder: f.Path("encoder"),
			Cross: f.Path("cross"), Decoder: f.Path("decoder"), Weights: f.Path("weights")})
	}
	if err != nil {
		if dev != nil {
			dev.Close()
		}
		return nil, err
	}
	return bridge.Wrap["transcribe"](&transcriber{t: t, dev: dev, model: e.Model, cpu: cpu}), nil
}

// transcriber is a transcription model of the engine (speech.Transcriber's). It runs one request
// at a time; others wait, told who is using it (bonsaiaid's clients that share it).
type transcriber struct {
	turn  syncx.Turn
	t     *transcribe.Transcriber
	dev   *bonsaiai.Device
	model string
	cpu   bool
}

func (t *transcriber) OnCPU() bool   { return t.cpu }
func (t *transcriber) Model() string { return t.model }
func (t *transcriber) OnNPU() bool   { return t.t.OnNPU() }

func (t *transcriber) Transcribe(ctx context.Context, pcm []float32, o speech.TranscribeOptions) (speech.Transcript, error) {
	unlock, err := t.turn.LockFor(ctx, t.model, "transcribing")
	if err != nil {
		return speech.Transcript{}, err
	}
	defer unlock()
	t0 := time.Now()
	res, err := t.t.Transcribe(ctx, pcm, transcribe.Options{Language: o.Language, Translate: o.Translate, MaxTokens: o.MaxTokens})
	if err != nil {
		return speech.Transcript{}, err
	}
	out := speech.Transcript{Text: strings.TrimSpace(res.Text), Took: time.Since(t0)}
	for _, w := range res.Windows {
		if out.Lang == "" {
			out.Lang = w.Language
		}
		out.Windows = append(out.Windows, speech.Window{Start: w.Start, Lang: w.Language, Tokens: len(w.Tokens),
			Features: w.Features, Encode: w.Encode, Decode: w.Decode})
		for _, s := range w.Segments {
			out.Segments = append(out.Segments, speech.Segment{Start: w.Start + s.Start, End: w.Start + s.End, Text: strings.TrimSpace(t.t.SegmentText(s))})
		}
	}
	if o.Translate {
		out.Lang = "en"
	}
	return out, nil
}

func (t *transcriber) Close() error {
	unlock, _ := t.turn.Lock(context.Background(), "", "closing", nil) // after the call running
	defer unlock()
	err := t.t.Close()
	if t.dev != nil {
		if e := t.dev.Close(); err == nil {
			err = e
		}
	}
	return err
}
