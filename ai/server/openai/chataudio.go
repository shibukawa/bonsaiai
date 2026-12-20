package openai

// Spoken answers of /v1/chat/completions: modalities ["text", "audio"] and audio {voice,
// format} as in OpenAI's API, the answer spoken by a speech model the server serves
// (speech.Speak: LFM3-Audio, Supertonic): audio.model names it (bonsaiai's; the server's default
// speech model when it names none). The chat model writes the answer; the speech model says it,
// sentence by sentence once it is written (speech.SpokenText: its Markdown is not said), in the
// language its letters are of (speech.GuessLanguage) unless audio.language says.
//
// Without stream, the message's audio is {id, data (base64 of the format), expires_at,
// transcript (the answer)} and its content null, as OpenAI's. With stream (format pcm16 alone, as
// OpenAI's) the answer comes as audio.transcript deltas, then the speech of each sentence as an
// audio.data delta of pcm16 (16 bit little endian mono at 24 kHz). An answer of tool calls alone
// is not spoken.
//
// A chat model that speaks in its own voice (text.Chatter.Speaks: LFM3-Audio-2B, LFM3-Omni-2B on
// AMD's NPU) says the answer itself when audio.model names no speech model and the request has no
// tools nor response_format: its speech is made between its text (text.ChatOptions.Speak), the
// stream's audio.data as it comes, not after the answer.

import (
	"cmp"
	"context"
	"encoding/base64"
	"fmt"
	"math/rand/v2"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/ai/flow"
	"github.com/shibukawa/bonsaiai/ai/speech"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// chatAudio is a chat request's audio: how its answer is spoken.
type chatAudio struct {
	Voice  string `json:"voice"`
	Format string `json:"format"`
	// Model is the speech model (bonsaiai's; "" for the server's default).
	Model string `json:"model"`
	// Language is the speech's (bonsaiai's; "" for the answer's letters').
	Language string `json:"language"`
}

// voicing is a request's spoken answer: the speech model, its entry (done when the request is)
// and the options.
type voicing struct {
	// own: the chat model's own voice (ownRate), no speech model (sp and en nil)
	own    bool
	sp     speaker
	en     *entry
	format string
	o      speech.SpeakOptions
	lang   string // audio.language
	id     string
}

// wantsAudio reports whether a request asks for a spoken answer.
func (req *chatRequest) wantsAudio() bool { return slices.Contains(req.Modalities, "audio") }

// voice checks a request's modalities and audio and takes its speech model; on false the error
// is answered. A request that asks for no audio is nil, true.
func (s *Server) voicing(w http.ResponseWriter, r *http.Request, req *chatRequest, c chatter) (*voicing, bool) {
	bad := func(msg string) { apiError(w, http.StatusBadRequest, "invalid_request_error", "", msg) }
	for _, m := range req.Modalities {
		if m != "text" && m != "audio" {
			bad(fmt.Sprintf("modalities: %q is not text or audio", m))
			return nil, false
		}
	}
	if !req.wantsAudio() {
		return nil, true
	}
	a := req.Audio
	if a == nil {
		a = &chatAudio{}
	}
	format := a.Format
	switch {
	case format == "" && req.Stream:
		format = "pcm16"
	case format == "":
		format = "wav"
	case req.Stream && format != "pcm16":
		bad("audio.format: a stream's speech is pcm16 (as OpenAI's)")
		return nil, false
	case format == "opus" || format == "aac":
		f := map[string]string{"opus": audiofile.Opus, "aac": audiofile.ADTS}[format]
		if err := audiofile.CanWrite(f); err != nil {
			apiError(w, http.StatusNotImplemented, "server_error", "codec_unavailable", format+": "+err.Error()+"; use wav, mp3, flac or pcm16")
			return nil, false
		}
	case format != "wav" && format != "mp3" && format != "flac" && format != "pcm16":
		bad("audio.format is wav, mp3, flac, opus, aac or pcm16")
		return nil, false
	}
	if sp, ok := c.(interface{ Speaks() bool }); ok && a.Model == "" && len(req.Tools) == 0 && req.ResponseFormat == nil && sp.Speaks() {
		return &voicing{own: true, format: format, lang: a.Language, id: fmt.Sprintf("audio_%d_%d", time.Now().Unix(), s.n.Add(1))}, true
	}
	en, code, _, msg := s.find(a.Model, catalog.KindSpeech)
	if en == nil {
		apiError(w, code, "invalid_request_error", "model_not_found",
			"modalities audio: the answer is spoken by a speech model the server serves (audio.model): "+msg)
		return nil, false
	}
	v, err := s.acquire(r.Context(), en)
	if err != nil {
		if r.Context().Err() == nil {
			apiError(w, http.StatusServiceUnavailable, "server_error", "model_not_loaded", fmt.Sprintf("%s could not be loaded: %v", en.name, err))
		}
		return nil, false
	}
	sp, ok := as[speaker](w, en, v)
	if !ok {
		s.done(en)
		return nil, false
	}
	return &voicing{sp: sp, en: en, format: format, lang: a.Language,
		o:  speech.SpeakOptions{Voice: voice(a.Voice), Seed: rand.Uint64()},
		id: fmt.Sprintf("audio_%d_%d", time.Now().Unix(), s.n.Add(1))}, true
}

// sentences are the parts of an answer spoken one after another, Markdown taken out.
func sentences(answer string) []string {
	var out []string
	for _, t := range flow.SplitSentences(speech.SpokenText(answer)) {
		if t = strings.TrimSpace(t); t != "" {
			out = append(out, t)
		}
	}
	return out
}

// speak says the sentences of an answer, each given to each as it is made; it stops at the
// first error.
func (s *Server) speak(ctx context.Context, v *voicing, answer string, each func(speech.Audio) error) error {
	o := v.o
	o.Language = v.lang
	if o.Language == "" {
		o.Language = speech.GuessLanguage(answer)
	}
	for _, t := range sentences(answer) {
		var a speech.Audio
		err := s.roomy(v.en, func() (err error) { a, err = v.sp.Speak(ctx, t, o); return })
		if err != nil {
			return err
		}
		if err := each(a); err != nil {
			return err
		}
	}
	return nil
}

// spoken is the message's audio of a whole answer (without stream).
func (s *Server) spoken(ctx context.Context, v *voicing, answer string) (map[string]any, error) {
	var all speech.Audio
	err := s.speak(ctx, v, answer, func(a speech.Audio) error {
		all.Rate = a.Rate
		all.Samples = append(all.Samples, a.Samples...)
		return nil
	})
	if err != nil {
		return nil, err
	}
	data, _, err := encodeSpeech(v.format, all)
	if err != nil {
		return nil, err
	}
	s.logf("%s: %s, %.1f seconds of speech", v.id, v.en.name, float64(len(all.Samples))/float64(max(all.Rate, 1)))
	return map[string]any{"id": v.id, "data": base64.StdEncoding.EncodeToString(data),
		"expires_at": time.Now().Add(time.Hour).Unix(), "transcript": answer}, nil
}

// ownRate is the rate of a chat model's own speech (LFM3-Audio's and LFM3-Omni's codec), which
// the deltas of a stream come at.
const ownRate = 24000

// ownAudio is the message's audio of a chat model's own speech (without stream).
func ownAudio(v *voicing, a text.Answer) (map[string]any, error) {
	data, _, err := encodeSpeech(v.format, speech.Audio{Samples: a.Audio, Rate: cmp.Or(a.AudioRate, ownRate)})
	if err != nil {
		return nil, err
	}
	return map[string]any{"id": v.id, "data": base64.StdEncoding.EncodeToString(data),
		"expires_at": time.Now().Add(time.Hour).Unix(), "transcript": a.Text}, nil
}
