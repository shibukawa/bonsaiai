package transcribe

// Cohere Transcribe 2 (internal/llm/cohereasr) on the NPU, as transformers'
// CohereAsrV2ForConditionalGeneration.generate does with greedy decoding, after
// CohereAsrV2Processor: audio over 30 seconds is cut at its quietest points into chunks of up to
// 35 seconds, each chunk's log mel frames go through the encoder (its program padded after the
// chunk, which its masks leave out), the cross program gives the decoder's cross attention keys
// and values, and the decoder reads the prompt ▁ <|startofcontext|> <|startoftranscript|>
// <|pnc|> <|verbatim|> (or <|clean|>) and the language (<|unklang|> when not given; the model
// does not say which it heard) and generates the chunk's text until <|endoftext|>. The chunks'
// texts are joined with a space, or without one for Japanese and Chinese. On AMD's NPU the
// encoder and the cross program are one graph and the host runs the subsampler (cohereProgram,
// iron_cohere.go).

import (
	"context"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/cohereasr"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// The feature extractor's chunking of long audio (CohereAsrFeatureExtractor).
const (
	cohereChunkSeconds   = 35 // max_audio_clip_s
	cohereSearchSeconds  = 5  // overlap_chunk_second: how far back from a chunk's end to look for a quiet point
	cohereEnergyWindow   = 1600
	cohereFastPathSecond = cohereChunkSeconds - cohereSearchSeconds
)

// cohereModel is a Cohere Transcribe checkpoint's tokenizer and prompt, and its programs: the
// converted ones (cohereConverted) or the graphs of tools/amd/iron_cohere_asr.py on AMD's NPU
// (ironCohere, iron_cohere.go).
type cohereModel struct {
	cfg    *cohereasr.Config
	vocab  *cohereasr.Vocab
	p      cohereProgram
	prompt []int32 // ▁ <|startofcontext|> <|startoftranscript|> <|pnc|>
}

// cohereProgram runs a Cohere Transcribe checkpoint's encoder and decoder.
type cohereProgram interface {
	// frames is the most mel frames of a chunk the encoder takes.
	frames() int
	// encode reads a chunk's log mel frames (frame major, mel bins wide, as cohereasr.Features
	// gives them), of which the first valid are the clip's, and gives the decoder its cross
	// attention's keys and values over the clip's positions.
	encode(ctx context.Context, feats []float32, valid int) error
	// reset starts the decoder at position 0.
	reset()
	// step reads one token at the next position and returns the logits after it.
	step(ctx context.Context, id int32) ([]float32, error)
	// positions is the decoder's KV cache; pos the next position.
	positions() int
	pos() int
	onNPU() bool
	Close() error
}

// newCohereModel reads the checkpoint's settings (config.json's raw) and its tokenizer tok.
func newCohereModel(raw []byte, tok string) (*cohereModel, error) {
	cfg, err := cohereasr.ParseConfig(raw)
	if err != nil {
		return nil, err
	}
	m := &cohereModel{cfg: cfg}
	if m.vocab, err = cohereasr.LoadVocab(tok); err != nil {
		return nil, err
	}
	for _, s := range []string{"▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>"} {
		id, ok := m.vocab.ID(s)
		if !ok {
			return nil, fmt.Errorf("transcribe: the tokenizer has no %s", s)
		}
		m.prompt = append(m.prompt, id)
	}
	return m, nil
}

// cohereConverted are the programs Prepare converts: the encoder, the cross program and the
// decoder with a KV cache the host holds.
type cohereConverted struct {
	cfg     *cohereasr.Config
	dec     *cohereasr.Decoder
	w       llm.Weights // the token embeddings, looked up per step
	enc     runner.Program
	crs     runner.Program
	sess    *decode.Session
	closers []io.Closer
	nframes int // the encoder's mel frames
}

// loadCohere loads the programs of a Cohere Transcribe checkpoint (Config) on dev.
func loadCohere(ctx context.Context, dev *bonsaiai.Device, c Config, raw []byte) (*Transcriber, error) {
	dec, err := cohereasr.ParseDecoderConfig(raw)
	if err != nil {
		return nil, err
	}
	m, err := newCohereModel(raw, firstNonEmpty(c.Tokenizer, filepath.Join(c.Dir, "tokenizer.json")))
	if err != nil {
		return nil, err
	}
	p := &cohereConverted{cfg: dec.Config, dec: dec}
	ok := false
	defer func() {
		if !ok {
			p.Close()
		}
	}()
	if p.w, err = llm.OpenWeights(firstNonEmpty(c.Weights, filepath.Join(c.Dir, "model.safetensors")), cohereasr.Arch); err != nil {
		return nil, err
	}
	if p.enc, err = runner.Open(ctx, dev, c.Encoder); err != nil {
		return nil, fmt.Errorf("transcribe: encoder: %w", err)
	}
	shape := p.enc.Inputs()["mask"]
	if len(shape) != 2 {
		return nil, fmt.Errorf("transcribe: the encoder %s has no input mask (1, frames)", c.Encoder)
	}
	p.nframes = shape[1]
	if p.crs, err = runner.Open(ctx, dev, c.Cross); err != nil {
		return nil, fmt.Errorf("transcribe: cross: %w", err)
	}
	s, cl, err := runner.OpenSession(ctx, dev, []string{c.Decoder}, dec)
	if err != nil {
		return nil, fmt.Errorf("transcribe: decoder: %w", err)
	}
	p.sess = s
	p.closers = append(p.closers, cl)
	ok = true
	m.p = p
	return &Transcriber{co: m}, nil
}

func firstNonEmpty(s ...string) string {
	for _, v := range s {
		if v != "" {
			return v
		}
	}
	return ""
}

func (m *cohereModel) onNPU() bool  { return m.p.onNPU() }
func (m *cohereModel) Close() error { return m.p.Close() }

func (p *cohereConverted) onNPU() bool    { return p.enc.OnNPU() && p.crs.OnNPU() }
func (p *cohereConverted) frames() int    { return p.nframes }
func (p *cohereConverted) reset()         { p.sess.Reset() }
func (p *cohereConverted) positions() int { return p.sess.Cache() }
func (p *cohereConverted) pos() int       { return p.sess.Pos() }

func (p *cohereConverted) Close() error {
	for _, x := range []runner.Program{p.enc, p.crs} {
		if x != nil {
			x.Close()
		}
	}
	for _, c := range p.closers {
		c.Close()
	}
	if p.w != nil {
		p.w.Close()
	}
	return nil
}

// encode runs the encoder on the chunk padded to its frames (its masks leave the padding out)
// and the cross program on its output, whose keys and values (and the clip's positions, xmask)
// are the decoder's inputs.
func (p *cohereConverted) encode(ctx context.Context, feats []float32, valid int) error {
	mels := p.cfg.Enc.MelBins
	x := make([]float32, p.nframes*mels)
	copy(x, feats[:valid*mels])
	mask := make([]float32, p.nframes)
	for i := range valid {
		mask[i] = 1
	}
	n := cohereasr.Tokens(p.nframes)
	pmask := make([]float32, n)
	for i := range cohereasr.Tokens(valid) {
		pmask[i] = 1
	}
	h, err := p.enc.Run(ctx, map[string][]float32{"x": x, "mask": mask, "pmask": pmask})
	if err != nil {
		return fmt.Errorf("transcribe: encoder: %w", err)
	}
	kv, err := p.crs.Run(ctx, map[string][]float32{"x": h})
	if err != nil {
		return fmt.Errorf("transcribe: cross: %w", err)
	}
	layers := p.cfg.Dec.NumLayers
	per := len(kv) / (2 * layers)
	buf := make([]byte, 2*per)
	for i := 0; i < layers; i++ {
		for j, name := range []string{"xk", "xv"} {
			bonsaiai.EncodeF16(buf, kv[(2*i+j)*per:(2*i+j+1)*per])
			if err := p.sess.SetInputF16(fmt.Sprintf("%s_%d", name, i), buf); err != nil {
				return err
			}
		}
	}
	mb := make([]byte, 2*n)
	bonsaiai.EncodeF16(mb, pmask)
	return p.sess.SetInputF16("xmask", mb)
}

func (p *cohereConverted) step(_ context.Context, id int32) ([]float32, error) {
	row, err := llm.TokenRow(p.w, p.dec, id)
	if err != nil {
		return nil, err
	}
	logits, err := p.sess.Step([][]float32{row})
	if err != nil {
		return nil, fmt.Errorf("transcribe: decoder: %w", err)
	}
	return logits, nil
}

// cohereLanguages are the languages of the checkpoints' prompt (chat_template.jinja).
var cohereLanguages = []string{"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}

// transcribe turns samples into text: one window per chunk.
func (m *cohereModel) transcribe(ctx context.Context, samples []float32, o Options) (Result, error) {
	var res Result
	if o.Translate {
		return res, fmt.Errorf("transcribe: Cohere Transcribe does not translate; transcribe, then translate with a chat model")
	}
	lang := "<|unklang|>"
	if o.Language != "" {
		if !slices.Contains(cohereLanguages, o.Language) {
			return res, fmt.Errorf("transcribe: language %q is not one of Cohere Transcribe's (%s)", o.Language, strings.Join(cohereLanguages, ", "))
		}
		lang = "<|" + o.Language + "|>"
	}
	mode := "<|verbatim|>"
	if o.Clean {
		mode = "<|clean|>"
	}
	prompt := slices.Clone(m.prompt)
	for _, s := range []string{mode, lang} {
		id, ok := m.vocab.ID(s)
		if !ok {
			return res, fmt.Errorf("transcribe: the tokenizer has no %s", s)
		}
		prompt = append(prompt, id)
	}
	var texts []string
	for _, ch := range cohereChunks(samples) {
		w, err := m.window(ctx, samples[ch[0]:ch[1]], prompt, o)
		if err != nil {
			return res, err
		}
		w.Start = time.Duration(ch[0]) * time.Second / cohereasr.SampleRate
		w.Language = o.Language
		res.Windows = append(res.Windows, w)
		if t := strings.TrimSpace(m.vocab.Decode(w.Tokens, true)); t != "" {
			texts = append(texts, t)
		}
	}
	sep := " "
	joined := strings.Join(texts, "")
	if o.Language == "ja" || o.Language == "zh" || o.Language == "" && chineseOrJapanese(joined) {
		sep = ""
	}
	res.Text = strings.Join(texts, sep)
	return res, nil
}

// window transcribes one chunk of up to 35 seconds.
func (m *cohereModel) window(ctx context.Context, samples []float32, prompt []int32, o Options) (Window, error) {
	var w Window
	t0 := time.Now()
	feats, valid := cohereasr.Features(samples, m.cfg.Enc.MelBins)
	if valid > m.p.frames() {
		return w, fmt.Errorf("transcribe: a chunk of %d frames, over the encoder's %d", valid, m.p.frames())
	}
	t1 := time.Now()
	w.Features = t1.Sub(t0)
	if err := m.p.encode(ctx, feats, valid); err != nil {
		return w, err
	}
	t2 := time.Now()
	w.Encode = t2.Sub(t1)

	m.p.reset()
	var logits []float32
	var err error
	for _, id := range prompt {
		if logits, err = m.p.step(ctx, id); err != nil {
			return w, err
		}
	}
	most := m.p.positions() - m.p.pos()
	if o.MaxTokens > 0 {
		most = min(most, o.MaxTokens)
	}
	eos := int32(m.cfg.EOSToken)
	for len(w.Tokens) < most {
		if err := ctx.Err(); err != nil {
			return w, err
		}
		next := argmax(logits)
		if next == eos {
			break
		}
		w.Tokens = append(w.Tokens, next)
		if len(w.Tokens) == most {
			break
		}
		if logits, err = m.p.step(ctx, next); err != nil {
			return w, err
		}
	}
	w.Decode = time.Since(t2)
	w.Segments = []Segment{{End: time.Duration(len(samples)) * time.Second / cohereasr.SampleRate, Tokens: w.Tokens}}
	return w, nil
}

// cohereChunks are the [start, end) of the chunks of samples, as CohereAsrFeatureExtractor splits
// them: whole up to 30 seconds; otherwise chunks of up to 35 seconds, each cut at the quietest
// 0.1 second (by RMS, at steps of 0.1 second) of its last 5 seconds.
func cohereChunks(samples []float32) [][2]int {
	total := len(samples)
	if float64(total)/cohereasr.SampleRate <= cohereFastPathSecond {
		return [][2]int{{0, total}}
	}
	size := cohereChunkSeconds * cohereasr.SampleRate
	search := cohereSearchSeconds * cohereasr.SampleRate
	if total <= size {
		return [][2]int{{0, total}}
	}
	var out [][2]int
	for idx := 0; idx < total; {
		if idx+size >= total {
			out = append(out, [2]int{idx, total})
			break
		}
		start := max(idx, idx+size-search)
		end := min(idx+size, total)
		split := idx + size
		if end > start {
			split = quietest(samples, start, end)
		}
		split = max(idx+1, min(split, total))
		out = append(out, [2]int{idx, split})
		idx = split
	}
	return out
}

// quietest is _find_split_point_energy: the start of the window of the least RMS in [start, end).
func quietest(samples []float32, start, end int) int {
	n := end - start
	if n <= cohereEnergyWindow {
		return (start + end) / 2
	}
	best, at := math.Inf(1), start
	for i := 0; i < n-cohereEnergyWindow; i += cohereEnergyWindow {
		var s float64
		for _, v := range samples[start+i : start+i+cohereEnergyWindow] {
			s += float64(v) * float64(v)
		}
		if e := math.Sqrt(s / cohereEnergyWindow); e < best {
			best, at = e, start+i
		}
	}
	return at
}

// chineseOrJapanese is _is_chinese_or_japanese_script: most letters of text are Chinese characters
// or kana.
func chineseOrJapanese(text string) bool {
	letters, cj := 0, 0
	for _, r := range text {
		if !unicode.IsLetter(r) {
			continue
		}
		letters++
		switch {
		case r >= 0x4E00 && r <= 0x9FFF, r >= 0x3400 && r <= 0x4DBF, r >= 0x20000 && r <= 0x2A6DF,
			r >= 0x2A700 && r <= 0x2B73F, r >= 0x2B740 && r <= 0x2B81F, r >= 0x2B820 && r <= 0x2CEAF,
			r >= 0xF900 && r <= 0xFAFF, r >= 0x2F800 && r <= 0x2FA1F, r >= 0x3040 && r <= 0x30FF,
			r >= 0x31F0 && r <= 0x31FF, r >= 0xFF66 && r <= 0xFF9F:
			cj++
		}
	}
	return 2*cj > letters
}
