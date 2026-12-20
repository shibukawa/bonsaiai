package engine

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/speech"
)

// The model's own voice (text.ChatOptions.Speak): LFM3-Audio-2B's and LFM3-Omni-2B's speech
// between their text (chat.Engine.GenerateMixed), its frames from the depth decoder and the codec
// of the speech model the definitions name in the setting speech (models.yaml settings.speech:
// LFM3-Audio-2B-TTS, LFM3-Omni-2B-TTS; speech.Voice), which is made ready at the first spoken
// answer.

// speakSystem is the system prompt of the model cards' voice chat.
const speakSystem = "Respond with interleaved text and audio."

// speakBlock is the frames decoded at once while the answer is spoken: one block of the model's.
const speakBlock = 12

// voices holds a chatter's speech output, opened once.
type voices struct {
	mu  sync.Mutex
	v   *speech.Voice
	err error
}

// speechModel is the speech model of a chat model's own voice (its setting speech), "" for none.
func (c *chatter) speechModel() string { return c.def.Settings["speech"] }

// Speaks reports whether the model answers in its own voice: its export writes its hidden state
// and its definitions name the speech model of its voice.
func (c *chatter) Speaks() bool { return c.speechModel() != "" && c.e.Speaks() }

// voice is the model's speech output: the speech model's export made ready (downloaded) and
// opened at the first call.
func (c *chatter) voice(ctx context.Context) (*speech.Voice, error) {
	c.vs.mu.Lock()
	defer c.vs.mu.Unlock()
	if c.vs.v != nil || c.vs.err != nil {
		return c.vs.v, c.vs.err
	}
	name := c.speechModel()
	m, ok := chat.Lookup(name)
	if !ok {
		c.vs.err = fmt.Errorf("text: %s's voice is the speech model %s, which the definitions do not have", c.model, name)
		return nil, c.vs.err
	}
	cfg, err := speech.PrepareAMD(chat.WithModel(ctx, m), m, c.e.LogWriter())
	if err != nil {
		return nil, fmt.Errorf("text: %s's voice (%s): %w", c.model, name, err) // not kept: a download may be tried again
	}
	if c.vs.v, err = speech.OpenVoice(ctx, cfg.Dir, c.e.LogWriter()); err != nil {
		return nil, fmt.Errorf("text: %s's voice (%s): %w", c.model, name, err)
	}
	return c.vs.v, nil
}

// closeVoice lets the speech output go.
func (c *chatter) closeVoice() {
	c.vs.mu.Lock()
	defer c.vs.mu.Unlock()
	if c.vs.v != nil {
		c.vs.v.Close()
		c.vs.v = nil
	}
}

// speak answers msgs in the model's text and voice.
func (c *chatter) speak(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	var a text.Answer
	switch {
	case !c.Speaks():
		return a, fmt.Errorf("text: %s does not speak in its own voice (LFM3-Audio-2B and LFM3-Omni-2B on AMD's NPU do)", c.model)
	case len(o.Tools) > 0 || o.Format != nil:
		return a, errors.New("text: a spoken answer takes no tools and no format")
	}
	if err := c.checkMedia(msgs); err != nil {
		return a, err
	}
	in, err := chatMessages(msgs)
	if err != nil {
		return a, err
	}
	in = spoken(in)
	mt, _ := c.e.MixedTokens()
	v, err := c.voice(ctx)
	if err != nil {
		return a, err
	}
	unlock, err := c.turn.LockFor(ctx, c.model, "speaking")
	if err != nil {
		return a, err
	}
	defer unlock()
	prompt, _, err := c.e.Template.Render(in, nil, chat.Options{NoThink: true})
	if err != nil {
		return a, err
	}
	a.Prompt = prompt + "<|mixed_start|>"
	var media []chat.Media
	for _, m := range in {
		media = append(media, m.Content.Media...)
	}
	ids, err := c.e.Tokens(ctx, prompt, media)
	if err != nil {
		return a, err
	}
	req := request(o.Sampling, c.Sampling(), o.MaxTokens, o.Seed)
	req.Prompt = append(ids, mt.Start)
	a.AudioRate = v.Rate()
	var gen []int32
	var sent string
	var pending [][]int32
	var decodeErr error
	dec := v.Decoder()
	ds := newDeltas(fn)
	decode := func(final bool) {
		if decodeErr != nil {
			return
		}
		pcm, err := dec.Add(ctx, pending...)
		pending = pending[:0]
		if err != nil {
			decodeErr = err
			return
		}
		if final {
			pcm = append(pcm, dec.Flush()...)
		}
		if len(pcm) > 0 {
			a.Audio = append(a.Audio, pcm...)
			ds.send(text.Delta{Audio: pcm}, len(gen))
		}
	}
	st, err := c.e.GenerateMixed(ctx, req, v, mt, func(sofar []int32) (bool, error) {
		gen = sofar
		t := validPrefix(spokenText(c.e, sofar))
		if d, ok := strings.CutPrefix(t, sent); ok && d != "" {
			sent = t
			if !ds.send(text.Delta{Text: d}, len(sofar)) {
				return true, nil
			}
		}
		return false, nil
	}, func(codes []int32) error {
		pending = append(pending, codes)
		if len(pending) >= speakBlock {
			decode(false)
		}
		return decodeErr
	})
	if err == nil {
		decode(true)
		err = decodeErr
	}
	ds.wait()
	a.Stats = stats(st)
	a.Raw = c.e.Tok.Decode(gen, false)
	a.Text = spokenText(c.e, gen)
	if fn != nil {
		if d, ok := strings.CutPrefix(a.Text, sent); ok && d != "" {
			fn(text.Delta{Text: d})
		}
	}
	a.Finish = st.Finish
	return a, err
}

// spokenText is the text of a spoken answer's tokens: without the markers and the end of turn.
func spokenText(e *chat.Engine, gen []int32) string {
	return strings.TrimSpace(e.Tok.Decode(gen, true))
}

// spoken is msgs with the model cards' system prompt of voice chat at the end of the system
// message (one put first when there is none).
func spoken(msgs []chat.Message) []chat.Message {
	msgs = slices.Clone(msgs)
	if len(msgs) > 0 && msgs[0].Role == "system" {
		c := msgs[0].Content
		if !strings.Contains(c.Text, speakSystem) {
			msgs[0].Content = chat.Content{Text: strings.TrimSpace(strings.TrimRight(c.Text, "\n") + "\n\n" + speakSystem), Media: c.Media}
		}
		return msgs
	}
	return append([]chat.Message{{Role: "system", Content: chat.Content{Text: speakSystem}}}, msgs...)
}
