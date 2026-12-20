package chat

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"time"
)

// A chat model that speaks between its text (LFM3-Audio-2B, LFM3-Omni-2B: "Respond with interleaved
// text and audio." and an answer that opens with <|mixed_start|>) writes blocks of MixedTokens.Text
// text tokens and MixedTokens.Audio speech frames in turn until <|text_end|> closes its text; the
// speech goes on to the depth decoder's end of audio, and then the answer goes on in text (to
// <|im_end|>), as the checkpoints' generate does (modeling_lfm3_audio.py, modeling_lfm3_omni.py
// _generate). A frame is a Voicer's: its codes from the text model's final hidden state, the frame
// fed back to the model as one row.

// Voicer is the speech output a speaking model's frames come from (speech.Voice).
type Voicer interface {
	// Frame samples a frame's codes from the hidden state h, hist the frames before it; eos when
	// it ends the speech.
	Frame(ctx context.Context, h []float32, hist [][]int32, rng *rand.Rand) (codes []int32, eos bool, err error)
	// Feedback is the row the model reads after a frame.
	Feedback(codes []int32) ([]float32, error)
	// EOSFrame is the frame the model reads after the end of the speech.
	EOSFrame() []int32
}

// MixedTokens are a speaking model's markers and its blocks' sizes (config.json's
// interleaved_n_text and interleaved_n_audio).
type MixedTokens struct {
	Start, TextEnd int32
	Text, Audio    int
	// Never are the tokens a text slot never picks: the placeholders of audio in and out (and of
	// images), which stand for rows, not text.
	Never []int32
}

// frameFed stands for a speech frame in the tokens in the cache (seq.fed): no token, no media's
// placeholder, so that no prompt is taken to share the cache past it.
const frameFed = math.MinInt32

// rowSession is a session that reads a row in place of a token and tells its final hidden state
// (ironSession of an export of --speech-hidden).
type rowSession interface {
	Hidden() []float32
	StepRow(row []float32) ([]float32, error)
}

// Speaks reports whether the model speaks between its text: its export writes its hidden state
// (iron_lfm3 --speech-hidden) and its tokenizer has the markers (MixedTokens).
func (e *Engine) Speaks() bool {
	if _, ok := e.MixedTokens(); !ok {
		return false
	}
	rs, ok := e.sess.(rowSession)
	if !ok {
		return false
	}
	if s, ok := e.sess.(*ironSession); ok {
		_, has := s.m.Buffers("decode")[HiddenBuffer]
		return has
	}
	return rs != nil
}

// MixedTokens are the model's markers of speech between text, false for a model without them.
func (e *Engine) MixedTokens() (MixedTokens, bool) {
	if e.Tok == nil {
		return MixedTokens{}, false
	}
	id := func(s string) (int32, bool) {
		ids := e.Tok.Encode(s)
		if len(ids) != 1 {
			return 0, false
		}
		return ids[0], true
	}
	start, ok1 := id("<|mixed_start|>")
	end, ok2 := id("<|text_end|>")
	if !ok1 || !ok2 {
		return MixedTokens{}, false
	}
	m := MixedTokens{Start: start, TextEnd: end, Text: 6, Audio: 12}
	for _, s := range []string{"<|audio|>", "<|audio_out|>", "<|image|>", "<|video|>"} {
		if t, ok := id(s); ok {
			m.Never = append(m.Never, t)
		}
	}
	return m, true
}

// GenerateMixed answers a prompt that ends with mt.Start in text and speech: the text tokens go to
// emit as Generate gives them (the answer so far), each frame's codes to frame, as they are made.
// It stops at a stop token in a text slot, MaxTokens slots (a frame is one), a full cache or a
// stop from emit. No drafts and no thinking budget: the blocks are the model's.
func (e *Engine) GenerateMixed(ctx context.Context, r Request, v Voicer, mt MixedTokens, emit func(gen []int32) (stop bool, err error), frame func(codes []int32) error) (st Stats, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return st, ErrClosed
	}
	if e.ir != nil && e.ir.Released() {
		if err := e.reload(ctx); err != nil {
			return st, err
		}
	}
	defer e.touch()
	rs, ok := e.sess.(rowSession)
	if !ok {
		return st, errors.New("chat: this model's runtime does not read a speech frame in place of a token")
	}
	st.Prompt = len(r.Prompt)
	switch {
	case len(r.Prompt) == 0:
		return st, errors.New("chat: empty prompt")
	case r.Prompt[len(r.Prompt)-1] != mt.Start:
		return st, errors.New("chat: a spoken answer's prompt ends with <|mixed_start|>")
	case len(r.Prompt) >= e.Context():
		return st, fmt.Errorf("%w: %d tokens, the cache holds %d", ErrContext, len(r.Prompt), e.Context())
	}
	t0 := time.Now()
	logits, err := e.prefill(ctx, r.Prompt, &st)
	if err != nil {
		return st, err
	}
	st.Prefill = time.Since(t0)
	seed := cmp.Or(r.Seed, rand.Uint64())
	st.Seed = seed
	rng := rand.New(rand.NewPCG(seed, 0))
	t1 := time.Now()
	defer func() { st.Decode, st.Cache = time.Since(t1), e.sess.Cache() }()
	never := make(map[int32]bool, len(mt.Never))
	for _, t := range mt.Never {
		never[t] = true
	}
	var gen []int32
	var frames [][]int32
	var mine []float32
	mixed, speaking, textDone, slots := true, false, false, mt.Text
	for {
		if r.MaxTokens > 0 && len(gen)+len(frames) >= r.MaxTokens {
			st.Finish = "length"
			return st, nil
		}
		if ok, err := e.room(1); err != nil {
			return st, err
		} else if !ok {
			st.Finish = "length"
			return st, nil
		}
		if err := ctx.Err(); err != nil {
			return st, err
		}
		if speaking {
			h := rs.Hidden()
			if h == nil {
				return st, errors.New("chat: the model's export writes no hidden state for its speech (iron_lfm3 --speech-hidden)")
			}
			codes, eos, err := v.Frame(ctx, h, frames, rng)
			if err != nil {
				return st, err
			}
			if eos {
				// the speech is over: the end frame read, the answer goes on in text
				codes, mixed, speaking = v.EOSFrame(), false, false
			} else {
				frames = append(frames, codes)
				st.Frames = len(frames)
				if err := frame(codes); err != nil {
					return st, err
				}
			}
			row, err := v.Feedback(codes)
			if err != nil {
				return st, err
			}
			if logits, err = e.stepRow(rs, row); err != nil {
				return st, err
			}
		} else {
			mine = append(mine[:0], logits...)
			for t := range never {
				if int(t) < len(mine) {
					mine[t] = float32(math.Inf(-1))
				}
			}
			tok := r.pick(mine, gen, rng)
			switch {
			case tok == mt.TextEnd && mixed && !textDone:
				// the text is over; its speech goes on to the end of audio
				textDone, speaking = true, true
			case e.Stops[tok]:
				st.Finish = "stop"
				return st, nil
			}
			gen = append(gen, tok)
			st.Generated = len(gen)
			if stop, err := emit(gen); err != nil {
				return st, err
			} else if stop {
				st.Finish = "stop"
				return st, nil
			}
			if logits, err = e.step([]int32{tok}); err != nil {
				return st, err
			}
			st.Calls++
		}
		if len(logits) == 0 {
			return st, fmt.Errorf("%w after %d tokens and %d frames", errEmptyLogits, len(gen), len(frames))
		}
		if mixed && !textDone {
			if slots--; slots == 0 {
				speaking = !speaking
				slots = map[bool]int{true: mt.Audio, false: mt.Text}[speaking]
			}
		}
	}
}

// stepRow runs a row (a speech frame fed back) on the session, as step runs tokens.
func (e *Engine) stepRow(rs rowSession, row []float32) ([]float32, error) {
	logits, err := rs.StepRow(row)
	if err != nil {
		e.sess.Reset()
		e.cur = seq{}
		return nil, err
	}
	e.cur.fed = append(e.cur.fed, frameFed)
	e.cur.last = logits
	return logits, nil
}

// LogWriter is where the engine logs what loading does (Config.Log; nil for none): what makes a
// speaking model's voice ready logs there too.
func (e *Engine) LogWriter() io.Writer { return e.log }

// textOnly are the tokens a text answer of a model that speaks never picks: the markers that
// open speech (<|mixed_start|>, <|audio_start|>), the end of a block of text between speech
// (<|text_end|>) and the placeholders that stand for rows (the model cards' suppress_mixed and
// suppress_audio_out); nil for another model. Asked for text, LFM3-Omni answered a clip with
// <|mixed_start|> and tags in place of its transcription; with the voice chat's system prompt, it
// began with <|text_end|> and went on repeating itself.
func (e *Engine) textOnly() []int32 {
	mt, ok := e.MixedTokens()
	if !ok {
		return nil
	}
	out := append([]int32{mt.Start, mt.TextEnd}, mt.Never...)
	if ids := e.Tok.Encode("<|audio_start|>"); len(ids) == 1 {
		out = append(out, ids[0])
	}
	return out
}

// banned makes the logits of the tokens ban unpickable.
func banned(l []float32, ban []int32) {
	for _, t := range ban {
		if t >= 0 && int(t) < len(l) {
			l[t] = float32(math.Inf(-1))
		}
	}
}
