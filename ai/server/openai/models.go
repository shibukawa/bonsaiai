package openai

import (
	"context"
	"fmt"
	"image"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/ai/speech"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// The kinds of models the server serves, and the endpoint of each.
var endpoints = map[catalog.Kind]string{
	catalog.KindChat:       "/v1/chat/completions",
	catalog.KindEmbed:      "/v1/embeddings",
	catalog.KindTranscribe: "/v1/audio/transcriptions",
	catalog.KindSpeech:     "/v1/audio/speech",
	catalog.KindImage:      "/v1/images/generations",
}

// Kinds are the kinds of models the server serves.
var Kinds = []catalog.Kind{catalog.KindChat, catalog.KindEmbed, catalog.KindTranscribe, catalog.KindSpeech, catalog.KindImage}

// openAINames are the names of OpenAI's own models, which a request for its kind takes as the
// default of the kind (the model the machine picks for the kind's use, Defaults).
var openAINames = map[string]catalog.Kind{
	"whisper-1": catalog.KindTranscribe, "gpt-4o-transcribe": catalog.KindTranscribe, "gpt-4o-mini-transcribe": catalog.KindTranscribe,
	"tts-1": catalog.KindSpeech, "tts-1-hd": catalog.KindSpeech, "gpt-4o-mini-tts": catalog.KindSpeech,
	"dall-e-2": catalog.KindImage, "dall-e-3": catalog.KindImage, "gpt-image-1": catalog.KindImage, "gpt-image-1-mini": catalog.KindImage,
}

// uses are the uses of the definitions that pick a model of each kind for the machine.
var uses = map[catalog.Kind]string{
	catalog.KindChat: "chat", catalog.KindEmbed: "embedding", catalog.KindTranscribe: "transcribe",
	catalog.KindSpeech: "speech", catalog.KindImage: "image",
}

// Model is a model the server lists besides Chats and Embedders: loaded at the first request
// that names it (or at Preload, Keep) and let go after Server.Idle without one, or listed as
// not available.
type Model struct {
	// Name is its name in the API (the definitions').
	Name string
	// Kind is one of Kinds.
	Kind     catalog.Kind
	Features []string
	// Load loads it: a *text.Chatter, *text.Embedder, *speech.Transcriber, *speech.Speaker or
	// *imagegen.Generator, by its Kind; Release lets it go. No Load: it is not available, and Why
	// says why ("not downloaded").
	Load    func(ctx context.Context) (any, error)
	Release func() error
	Why     string
	// Keep loads it at Preload and keeps it, as Chats and Embedders are.
	Keep bool
}

// chatter is what the server uses of a chat model: *text.Chatter, or a fake in tests.
type chatter interface {
	Name() string
	Model() string
	Features() []string
	Thinks() bool
	Sampling() text.Sampling
	Context() int
	Images() bool
	Audio() bool
	Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error)
	Count(ctx context.Context, msgs []text.Message, o text.ChatOptions) (int, error)
}

// embedder is what the server uses of an embedding model: *text.Embedder, or a fake.
type embedder interface {
	Name() string
	Model() string
	Dim() int
	MaxTokens() int
	Embed(ctx context.Context, s string, o text.EmbedOptions) (text.Embedding, error)
}

// transcriber is what the server uses of a transcription model: *speech.Transcriber, or a fake.
type transcriber interface {
	Model() string
	Transcribe(ctx context.Context, pcm []float32, o speech.TranscribeOptions) (speech.Transcript, error)
}

// speaker is what the server uses of a speech model: *speech.Speaker, or a fake.
type speaker interface {
	Model() string
	Rate() int
	Paces() bool
	Speak(ctx context.Context, text string, o speech.SpeakOptions) (speech.Audio, error)
}

// imager is what the server uses of a picture model: *imagegen.Generator, or a fake.
type imager interface {
	Model() string
	Edits() bool
	Sizes() []image.Point
	EditSizes() []image.Point
	GenerateAll(ctx context.Context, prompts []string, o imagegen.Options) (*imagegen.Pictures, error)
}

// entry is a model of the list: loaded for good (pinned), loaded when asked for, or not
// available (why).
type entry struct {
	name     string
	alias    string // the definitions' name of the model, when it is not name (an export's on AMD's NPU)
	kind     catalog.Kind
	features []string
	why      string
	pinned   bool
	get      func(ctx context.Context) (any, error)
	release  func() error

	mu      sync.Mutex
	loading chan struct{} // closed when the load at hand ends (nil: none)
	v       any           // the model loaded (nil: not loaded)
	active  int           // requests using it
	last    time.Time
	timer   *time.Timer
}

func (en *entry) available() bool { return en.why == "" }

// named reports whether a request's model names en: its name, or the definitions' name of it.
func (en *entry) named(name string) bool {
	return strings.EqualFold(en.name, name) || en.alias != "" && strings.EqualFold(en.alias, name)
}

// alias is the definitions' name of a model that calls itself name ("" when the two are one).
func alias(name, model string) string {
	if strings.EqualFold(name, model) {
		return ""
	}
	return model
}

// loaded is the model in memory (nil for none).
func (en *entry) loaded() any {
	en.mu.Lock()
	defer en.mu.Unlock()
	return en.v
}

// entries are the models of the list: Chats, Embedders, then Others, made once.
func (s *Server) entries() []*entry {
	s.once.Do(func() {
		if s.list != nil { // set by a test
			return
		}
		for _, c := range s.Chats {
			s.list = append(s.list, &entry{name: c.Name(), alias: alias(c.Name(), c.Model()), kind: catalog.KindChat, features: c.Features(), pinned: true, v: c})
		}
		for _, e := range s.Embedders {
			f := []string{}
			if s.Catalog != nil {
				if m, ok := s.Catalog.Model(e.Model()); ok && m.Features != nil {
					f = m.Features
				}
			}
			s.list = append(s.list, &entry{name: e.Name(), alias: alias(e.Name(), e.Model()), kind: catalog.KindEmbed, features: f, pinned: true, v: e})
		}
		for _, m := range s.Others {
			if slices.ContainsFunc(s.list, func(en *entry) bool { return en.named(m.Name) }) {
				continue
			}
			en := &entry{name: m.Name, kind: m.Kind, features: m.Features, why: m.Why, release: m.Release, pinned: m.Keep, get: m.Load}
			if en.get == nil && en.why == "" {
				en.why = "not available"
			}
			s.list = append(s.list, en)
		}
	})
	return s.list
}

// Preload loads the models of Others to keep (Model.Keep).
func (s *Server) Preload(ctx context.Context) error {
	for _, en := range s.entries() {
		if en.pinned && en.get != nil && en.available() {
			if _, err := s.acquire(ctx, en); err != nil {
				return fmt.Errorf("%s: %w", en.name, err)
			}
			s.done(en)
		}
	}
	return nil
}

// acquire is en's model, loaded if it is not (one load at a time; the others wait for it),
// counted as in use until done.
func (s *Server) acquire(ctx context.Context, en *entry) (any, error) {
	for {
		en.mu.Lock()
		if en.v != nil {
			en.active++
			if en.timer != nil {
				en.timer.Stop()
				en.timer = nil
			}
			v := en.v
			en.mu.Unlock()
			return v, nil
		}
		if ch := en.loading; ch != nil {
			en.mu.Unlock()
			select {
			case <-ch:
				continue
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		if en.get == nil {
			en.mu.Unlock()
			return nil, fmt.Errorf("%s is not available: %s", en.name, en.why)
		}
		ch := make(chan struct{})
		en.loading = ch
		en.mu.Unlock()

		s.logf("loading %s", en.name)
		t0 := time.Now()
		v, err := en.get(context.WithoutCancel(ctx)) // a request given up does not waste the load
		if npuFull(err) && s.makeRoom(en) > 0 {
			v, err = en.get(context.WithoutCancel(ctx))
		}
		if err == nil && v == nil {
			err = fmt.Errorf("%s: nothing was loaded", en.name)
		}
		en.mu.Lock()
		en.loading = nil
		close(ch)
		if err != nil {
			en.mu.Unlock()
			s.logf("%s: %v", en.name, err)
			return nil, err
		}
		en.v = v
		en.active++
		en.mu.Unlock()
		s.logf("loaded %s in %.1fs", en.name, time.Since(t0).Seconds())
		return v, nil
	}
}

// done ends a request's use of en; a model loaded when asked for is let go after Idle without
// another.
func (s *Server) done(en *entry) {
	en.mu.Lock()
	defer en.mu.Unlock()
	en.active--
	en.last = time.Now()
	if en.pinned || s.Idle <= 0 || en.active > 0 || s.closed.Load() {
		return
	}
	if en.timer != nil {
		en.timer.Stop()
	}
	en.timer = time.AfterFunc(s.Idle, func() { s.unload(en) })
}

// unload lets en go when no request uses it and it has been idle for Idle.
func (s *Server) unload(en *entry) {
	en.mu.Lock()
	defer en.mu.Unlock() // held while it is let go: a request for it waits, then loads it anew
	if en.v == nil || en.pinned || en.active > 0 || s.closed.Load() || time.Since(en.last) < s.Idle {
		return
	}
	en.v, en.timer = nil, nil
	if en.release != nil {
		if err := en.release(); err != nil {
			s.logf("%s: %v", en.name, err)
			return
		}
	}
	s.logf("let %s go after %s without a request", en.name, s.Idle)
}

// npuFull reports whether err says the NPU had no room left for a model's programs: AMD's NPU
// runs a few hardware contexts at once, a model's programs taking some (CREATE_HWCTX fails when
// the columns are taken).
func npuFull(err error) bool {
	return err != nil && strings.Contains(err.Error(), "CREATE_HWCTX")
}

// makeRoom lets go the models loaded besides keep that no request uses and that can be loaded
// again (those of Chats and Embedders cannot), so that keep's programs find room on the NPU; it
// returns how many it let go.
func (s *Server) makeRoom(keep *entry) int {
	n := 0
	for _, en := range s.entries() {
		if en == keep || en.get == nil {
			continue
		}
		en.mu.Lock()
		if en.v != nil && en.active == 0 {
			en.v = nil
			if en.timer != nil {
				en.timer.Stop()
				en.timer = nil
			}
			if en.release != nil {
				if err := en.release(); err != nil {
					s.logf("%s: %v", en.name, err)
				}
			}
			s.logf("let %s go: the NPU had no room for %s", en.name, keep.name)
			n++
		}
		en.mu.Unlock()
	}
	return n
}

// roomy runs call, and once more after makeRoom when the NPU had no room for en's programs (a
// model that opens them at its first call, such as a picture model's at a size).
func (s *Server) roomy(en *entry, call func() error) error {
	err := call()
	if npuFull(err) && s.makeRoom(en) > 0 {
		err = call()
	}
	return err
}

// Close stops letting idle models go; the Runtime's Close lets the models go.
func (s *Server) Close() {
	s.closed.Store(true)
	for _, en := range s.entries() {
		en.mu.Lock()
		if en.timer != nil {
			en.timer.Stop()
			en.timer = nil
		}
		en.mu.Unlock()
	}
}

// find is the model of the kind a request's model field names: a model of the list by its name
// (or a use or a family of the definitions that picks it here, pick), the default of the kind
// when it names none or one of OpenAI's own models of the kind (whisper-1, tts-1, dall-e-3,
// ...), or the only one available of the kind whatever it names. It returns nil with the
// error's status, code and message.
func (s *Server) find(model string, kind catalog.Kind) (*entry, int, string, string) {
	list := s.entries()
	if k, ok := openAINames[strings.ToLower(model)]; ok && k == kind {
		model = ""
	}
	byName := func(name string) *entry {
		for _, en := range list {
			if en.named(name) {
				return en
			}
		}
		return nil
	}
	en := byName(model)
	if en == nil && model != "" {
		if p := s.pick(model, kind); p != "" {
			en = byName(p)
		}
	}
	if en != nil {
		switch {
		case en.kind != kind:
			return nil, http.StatusBadRequest, "model_not_found", fmt.Sprintf("%s is not a %s model: use %s", en.name, kind, endpoints[en.kind])
		case !en.available():
			return nil, http.StatusNotFound, "model_not_available", fmt.Sprintf("%s is not available here: %s", en.name, en.why)
		}
		return en, 0, "", ""
	}
	var names []string
	var only *entry
	for _, en := range list {
		if en.kind == kind && en.available() {
			names = append(names, en.name)
			only = en
		}
	}
	if model == "" {
		if d := s.defaultOf(kind); d != nil {
			return d, 0, "", ""
		}
	}
	switch len(names) {
	case 0:
		return nil, http.StatusNotFound, "model_not_found", fmt.Sprintf("no %s model is ready here: add one to --model (bonsaiai-chat models, bonsaiai-audio and bonsaiai-image show them)", kind)
	case 1:
		return only, 0, "", ""
	}
	if model == "" {
		return nil, http.StatusNotFound, "model_not_found", fmt.Sprintf("name the %s model: one of %s", kind, strings.Join(names, ", "))
	}
	return nil, http.StatusNotFound, "model_not_found", fmt.Sprintf("no %s model %q: the model is one of %s", kind, model, strings.Join(names, ", "))
}

// defaultOf is the model of the kind a request that names none goes to: Defaults' of the
// kind, else the first loaded for good, else the one the kind's use picks here (transcribe,
// speech, image), when it is available (nil for none).
func (s *Server) defaultOf(kind catalog.Kind) *entry {
	name := s.Defaults[kind]
	list := s.entries()
	for _, en := range list {
		if en.kind == kind && en.available() && (name != "" && en.named(name) || name == "" && en.pinned) {
			return en
		}
	}
	if name == "" {
		if p := s.pick(uses[kind], kind); p != "" {
			for _, en := range list {
				if en.kind == kind && en.available() && en.named(p) {
					return en
				}
			}
		}
	}
	return nil
}

// SetDefault makes the model named (as a request names one) the default of its kind (Defaults).
func (s *Server) SetDefault(name string) error {
	for _, kind := range Kinds {
		en, code, _, msg := s.find(name, kind)
		if en == nil && code == http.StatusNotFound && strings.Contains(msg, "not available") {
			return fmt.Errorf("%s", msg)
		}
		if en == nil || (!en.named(name) && !en.named(s.pick(name, kind))) {
			continue
		}
		if s.Defaults == nil {
			s.Defaults = map[catalog.Kind]string{}
		}
		s.Defaults[kind] = en.name
		return nil
	}
	return fmt.Errorf("no model %q to make the default (bonsaiai-chat models shows them)", name)
}

// pick is the model of the kind that a family or a use named model picks here (Catalog.Find),
// "" for none: a model's own name picks none, as no name of the definitions does.
func (s *Server) pick(model string, kind catalog.Kind) string {
	if s.Catalog == nil || model == "" {
		return ""
	}
	if _, ok := s.Catalog.Model(model); ok {
		return ""
	}
	var u ai.Requirement
	switch kind {
	case catalog.KindChat:
		u = text.Chat(model)
	case catalog.KindEmbed:
		u = text.Embed(model)
	case catalog.KindTranscribe:
		u = speech.Transcribe(model)
	case catalog.KindSpeech:
		u = speech.Speak(model)
	case catalog.KindImage:
		u = imagegen.Generate(model)
	default:
		return ""
	}
	if m, err := s.Catalog.Find(model, u); err == nil && m.Kind == string(kind) {
		return m.Name
	}
	return ""
}
