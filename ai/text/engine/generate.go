package engine

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync/atomic"
	"unicode/utf8"

	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/mediafile"
)

// request is the generation of the options given: sampling s (nil: def), maxTokens (0: 1024,
// Unlimited: until the cache is full) and seed.
func request(s *text.Sampling, def text.Sampling, maxTokens int, seed uint64) chat.Request {
	sm := cmp.Or(s, &def)
	r := chat.Request{Sampling: chat.Sampling{Temperature: sm.Temperature, TopK: sm.TopK, TopP: sm.TopP, Repetition: sm.Repetition}, Seed: seed}
	switch {
	case maxTokens == 0:
		r.MaxTokens = 1024
	case maxTokens > 0:
		r.MaxTokens = maxTokens
	}
	return r
}

// thinkBudget is text.ChatOptions.ThinkBudget as the engine takes it (0: none).
func thinkBudget(b int) int {
	switch {
	case b == 0:
		return 1024
	case b < 0:
		return 0
	}
	return b
}

// generate answers msgs on e as bonsaiai-chat and its server do: it renders the prompt, reads it,
// generates, tells fn what each token adds (holding back what may become a stop text) and takes
// the answer apart.
func generate(ctx context.Context, e *chat.Engine, msgs []chat.Message, tools []chat.Tool, opts chat.Options, req chat.Request, budget int, stops []string, fn func(text.Delta) bool) (text.Answer, error) {
	var a text.Answer
	prompt, thinking, err := e.Template.Render(msgs, tools, opts)
	if err != nil {
		return a, err
	}
	a.Prompt = prompt
	var media []chat.Media
	for _, m := range msgs {
		media = append(media, m.Content.Media...)
	}
	ids, err := e.Tokens(ctx, prompt, media)
	if err != nil {
		return a, err
	}
	req.Prompt, req.Think = ids, e.ThinkLimit(budget, thinking, len(tools) > 0)
	hold := 0 // the text held back while it may become a stop text
	for _, st := range stops {
		hold = max(hold, len(st)-1)
	}
	cut := func(c string) (string, bool) {
		for _, st := range stops {
			if i := strings.Index(c, st); st != "" && i >= 0 {
				return c[:i], true
			}
		}
		return c, false
	}
	var sent chat.Stream
	var gen []int32
	called := false // fn said to stop
	ds := newDeltas(fn)
	st, err := e.Generate(ctx, req, func(sofar []int32) (bool, error) {
		gen = sofar
		p := e.Template.Parse(e.Tok.Decode(sofar, false), thinking, tools, false)
		c, stopped := cut(p.Content)
		if fn == nil {
			return stopped, nil
		}
		if !stopped && !p.Calling {
			c = validPrefix(c[:max(0, len(c)-hold)])
		}
		if dr, dc := sent.Next(p.Reasoning, c); dr != "" || dc != "" {
			if !ds.send(text.Delta{Reasoning: dr, Text: dc}, len(sofar)) {
				return true, nil
			}
		}
		return stopped, nil
	})
	if n := ds.wait(); n >= 0 {
		called = true
		gen = gen[:min(n, len(gen))]
	}
	a.Stats = stats(st)
	a.Raw = e.Tok.Decode(gen, false)
	p := e.Template.Parse(a.Raw, thinking, tools, true)
	a.Text, _ = cut(p.Content)
	a.Reasoning = p.Reasoning
	for _, tc := range p.ToolCalls {
		a.ToolCalls = append(a.ToolCalls, text.ToolCall{ID: tc.ID, Name: tc.Function.Name, Arguments: tc.Function.Arguments})
	}
	a.Finish = st.Finish
	if len(a.ToolCalls) > 0 {
		a.Finish = "tool_calls"
	}
	if err != nil {
		return a, err
	}
	if fn != nil && !called {
		// what the last parse adds (a tail held back while it might have begun a call)
		if dr, dc := sent.Next(a.Reasoning, a.Text); dr != "" || dc != "" {
			fn(text.Delta{Reasoning: dr, Text: dc})
		}
	}
	return a, nil
}

// rawPrompt is the prompt of a request with text.ChatOptions.Raw: its one message's text.
func rawPrompt(msgs []text.Message, o text.ChatOptions) (string, error) {
	switch {
	case len(msgs) != 1:
		return "", fmt.Errorf("text: a raw prompt is one message, not %d", len(msgs))
	case len(o.Tools) > 0:
		return "", errors.New("text: a raw prompt calls no tools")
	}
	if len(msgs[0].Media) > 0 {
		return "", fmt.Errorf("%w: a raw prompt is text alone", text.ErrMedia)
	}
	if msgs[0].Parts == nil {
		return msgs[0].Text, nil
	}
	var sb strings.Builder
	for _, p := range msgs[0].Parts {
		if p.Media != nil {
			return "", fmt.Errorf("%w: a raw prompt is text alone", text.ErrMedia)
		}
		sb.WriteString(p.Text)
	}
	return sb.String(), nil
}

// generateRaw continues prompt as it is on e, after the model's beginning of sequence alone
// (chat.Begin): the answer is the text generated, cut at the first of stops, which fn is told
// as it comes (holding back what may become a stop text).
func generateRaw(ctx context.Context, e *chat.Engine, prompt string, req chat.Request, stops []string, fn func(text.Delta) bool) (text.Answer, error) {
	a := text.Answer{Prompt: chat.Begin(e.Template) + prompt}
	ids, err := e.Tokens(ctx, a.Prompt, nil)
	if err != nil {
		return a, err
	}
	req.Prompt = ids
	hold := 0
	for _, st := range stops {
		hold = max(hold, len(st)-1)
	}
	cut := func(c string) (string, bool) {
		for _, st := range stops {
			if i := strings.Index(c, st); st != "" && i >= 0 {
				return c[:i], true
			}
		}
		return c, false
	}
	var gen []int32
	sent := 0 // bytes of the text told to fn
	ds := newDeltas(fn)
	st, err := e.Generate(ctx, req, func(sofar []int32) (bool, error) {
		gen = sofar
		c, stopped := cut(e.Tok.Decode(sofar, false))
		if fn == nil {
			return stopped, nil
		}
		if !stopped {
			c = validPrefix(c[:max(0, len(c)-hold)])
		}
		if len(c) > sent {
			if !ds.send(text.Delta{Text: c[sent:]}, len(sofar)) {
				return true, nil
			}
			sent = len(c)
		}
		return stopped, nil
	})
	refused := false
	if n := ds.wait(); n >= 0 {
		refused = true
		gen = gen[:min(n, len(gen))]
	}
	a.Stats = stats(st)
	a.Raw = e.Tok.Decode(gen, false)
	a.Text, _ = cut(a.Raw)
	a.Finish = st.Finish
	if err != nil {
		return a, err
	}
	if fn != nil && !refused && len(a.Text) > sent {
		fn(text.Delta{Text: a.Text[sent:]})
	}
	return a, nil
}

// deltas tells fn the deltas of a generation in order on a goroutine of its own, so that the
// generation does not wait for each: fn is often the client's callback over the daemon's socket,
// a round trip a step (on Windows, the processes woken in turn, several milliseconds: LFM3-1.7B's
// step on the Hexagon NPU waited 8 ms for it after a call of 28). A delta fn refuses stops the
// generation at the next step; the answer is cut back to the tokens it was made of.
type deltas struct {
	ch   chan delta
	done chan struct{}
	stop atomic.Int64 // the tokens of the delta fn refused, -1 for none
}

type delta struct {
	d text.Delta
	n int // tokens generated
}

func newDeltas(fn func(text.Delta) bool) *deltas {
	t := &deltas{ch: make(chan delta, 1024), done: make(chan struct{})}
	t.stop.Store(-1)
	go func() {
		defer close(t.done)
		for x := range t.ch {
			if fn == nil || t.stop.Load() >= 0 {
				continue
			}
			if !fn(x.d) {
				t.stop.Store(int64(x.n))
			}
		}
	}()
	return t
}

// send queues d, made of the first n tokens generated; false once fn has refused one.
func (t *deltas) send(d text.Delta, n int) bool {
	if t.stop.Load() >= 0 {
		return false
	}
	t.ch <- delta{d, n}
	return true
}

// wait waits for fn to have been told every delta and returns the tokens of the one it refused,
// -1 when it took all.
func (t *deltas) wait() int {
	close(t.ch)
	<-t.done
	return int(t.stop.Load())
}

func stats(s chat.Stats) text.Stats {
	return text.Stats{Prompt: s.Prompt, Reused: s.Reused, Restored: s.Restored, Generated: s.Generated, Prefill: s.Prefill, Decode: s.Decode,
		Drafted: s.Drafted, Accepted: s.Accepted, Calls: s.Calls, Cache: s.Cache, Seed: s.Seed, ThinkCut: s.ThinkCut, ThinkLooped: s.ThinkLooped, Looped: s.Looped}
}

// validPrefix is s without an incomplete UTF-8 character at its end.
func validPrefix(s string) string {
	for i := 0; i < utf8.UTFMax && len(s) > 0 && !utf8.ValidString(s); i++ {
		s = s[:len(s)-1]
	}
	return s
}

// chatMessages are msgs as the engine takes them: each medium a MediaMarker in the text.
func chatMessages(msgs []text.Message) ([]chat.Message, error) {
	out := make([]chat.Message, len(msgs))
	for i, m := range msgs {
		cm := chat.Message{Role: m.Role, ToolCallID: m.ToolCallID, Name: m.Name}
		if m.Reasoning != "" {
			r := m.Reasoning
			cm.Reasoning = &r
		}
		for _, tc := range m.ToolCalls {
			var c chat.ToolCall
			c.ID, c.Type, c.Function.Name, c.Function.Arguments = tc.ID, "function", tc.Name, tc.Arguments
			cm.ToolCalls = append(cm.ToolCalls, c)
		}
		if len(m.Parts) > 0 {
			var parts []string
			var media []chat.Media
			for _, p := range m.Parts {
				if p.Media == nil {
					parts = append(parts, p.Text)
					continue
				}
				md, err := chatMedia(*p.Media)
				if err != nil {
					return nil, err
				}
				parts, media = append(parts, chat.MediaMarker), append(media, md)
			}
			cm.Content = chat.PartsContent(parts, media)
		} else {
			cm.Content = chat.Content{Text: strings.Repeat(chat.MediaMarker, len(m.Media)) + m.Text}
			for _, md := range m.Media {
				c, err := chatMedia(md)
				if err != nil {
					return nil, err
				}
				cm.Content.Media = append(cm.Content.Media, c)
			}
		}
		out[i] = cm
	}
	return out, nil
}

// chatMedia is m as the engine reads it: an image's data URL, or a clip as base64 (any format
// internal/audio.Decode reads).
func chatMedia(m text.Media) (chat.Media, error) {
	if m.URL != "" {
		return chat.Media{Audio: m.Audio, Data: m.URL}, nil
	}
	if m.Audio {
		return chat.Media{Audio: true, Data: base64.StdEncoding.EncodeToString(m.Data)}, nil
	}
	mime := mediafile.ImageMIME(m.Data)
	if mime == "" {
		return chat.Media{}, fmt.Errorf("%w: %s, not an image (PNG, JPEG, GIF, HEIC, AVIF)", text.ErrMedia, http.DetectContentType(m.Data))
	}
	return chat.Media{Data: "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(m.Data)}, nil
}

// chatTools are tools as the engine takes them.
func chatTools(tools []text.Tool) ([]chat.Tool, error) {
	var out []chat.Tool
	for _, t := range tools {
		raw, err := t.MarshalJSON()
		if err != nil {
			return nil, err
		}
		var ct chat.Tool
		if err := json.Unmarshal(raw, &ct); err != nil {
			return nil, fmt.Errorf("text: the tool %s: %w", t.Name, err)
		}
		out = append(out, ct)
	}
	return out, nil
}
