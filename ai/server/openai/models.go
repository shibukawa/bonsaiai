package openai

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/hwnpu/ai/text"
	"github.com/shibukawa/hwnpu/internal/catalog"
)

// Model is a model the server lists besides Chats and Embedders: loaded at the first request
// that names it and let go after Server.Idle without one, or listed as not available.
type Model struct {
	// Name is its name in the API (the definitions').
	Name string
	// Kind is catalog.KindChat or catalog.KindEmbed.
	Kind     catalog.Kind
	Features []string
	// Chat or Embed loads it, by its Kind; Release lets it go. Neither: it is not available,
	// and Why says why ("not downloaded").
	Chat    func(ctx context.Context) (*text.Chatter, error)
	Embed   func(ctx context.Context) (*text.Embedder, error)
	Release func() error
	Why     string
}

// chatter is what the server uses of a chat model: *text.Chatter, or a fake in tests.
type chatter interface {
	Name() string
	Model() string
	Features() []string
	Thinks() bool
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

// entry is a model of the list: loaded for good (pinned), loaded when asked for, or not
// available (why).
type entry struct {
	name     string
	alias    string // the definitions' name of the model, when it is not name (an export's on AMD's NPU)
	kind     catalog.Kind
	features []string
	why      string
	pinned   bool
	getChat  func(ctx context.Context) (chatter, error)
	getEmbed func(ctx context.Context) (embedder, error)
	release  func() error

	mu      sync.Mutex
	loading chan struct{} // closed when the load at hand ends (nil: none)
	c       chatter
	e       embedder
	active  int // requests using it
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

// loaded reports whether the model is in memory. The caller holds en.mu.
func (en *entry) loaded() bool { return en.c != nil || en.e != nil }

// entries are the models of the list: Chats, Embedders, then Others, made once.
func (s *Server) entries() []*entry {
	s.once.Do(func() {
		if s.list != nil { // set by a test
			return
		}
		for _, c := range s.Chats {
			s.list = append(s.list, &entry{name: c.Name(), alias: alias(c.Name(), c.Model()), kind: catalog.KindChat, features: c.Features(), pinned: true, c: c})
		}
		for _, e := range s.Embedders {
			f := []string{}
			if s.Catalog != nil {
				if m, ok := s.Catalog.Model(e.Model()); ok && m.Features != nil {
					f = m.Features
				}
			}
			s.list = append(s.list, &entry{name: e.Name(), alias: alias(e.Name(), e.Model()), kind: catalog.KindEmbed, features: f, pinned: true, e: e})
		}
		for _, m := range s.Others {
			if slices.ContainsFunc(s.list, func(en *entry) bool { return en.named(m.Name) }) {
				continue
			}
			en := &entry{name: m.Name, kind: m.Kind, features: m.Features, why: m.Why, release: m.Release}
			switch {
			case m.Kind == catalog.KindChat && m.Chat != nil:
				get := m.Chat
				en.getChat = func(ctx context.Context) (chatter, error) { return get(ctx) }
			case m.Kind == catalog.KindEmbed && m.Embed != nil:
				get := m.Embed
				en.getEmbed = func(ctx context.Context) (embedder, error) { return get(ctx) }
			case en.why == "":
				en.why = "not available"
			}
			s.list = append(s.list, en)
		}
	})
	return s.list
}

// acquire loads en if it is not loaded (one load at a time; the others wait for it) and counts
// a request using it, until release.
func (s *Server) acquire(ctx context.Context, en *entry) error {
	for {
		en.mu.Lock()
		if en.loaded() {
			en.active++
			if en.timer != nil {
				en.timer.Stop()
				en.timer = nil
			}
			en.mu.Unlock()
			return nil
		}
		if ch := en.loading; ch != nil {
			en.mu.Unlock()
			select {
			case <-ch:
				continue
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		if en.getChat == nil && en.getEmbed == nil {
			en.mu.Unlock()
			return fmt.Errorf("%s is not available: %s", en.name, en.why)
		}
		ch := make(chan struct{})
		en.loading = ch
		en.mu.Unlock()

		s.logf("loading %s", en.name)
		t0 := time.Now()
		lctx := context.WithoutCancel(ctx) // a request given up does not waste the load
		var (
			c   chatter
			e   embedder
			err error
		)
		if en.getChat != nil {
			c, err = en.getChat(lctx)
		} else {
			e, err = en.getEmbed(lctx)
		}
		en.mu.Lock()
		en.loading = nil
		close(ch)
		if err != nil {
			en.mu.Unlock()
			s.logf("%s: %v", en.name, err)
			return err
		}
		en.c, en.e = c, e
		en.active++
		en.mu.Unlock()
		s.logf("loaded %s in %.1fs", en.name, time.Since(t0).Seconds())
		return nil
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
	if !en.loaded() || en.pinned || en.active > 0 || s.closed.Load() || time.Since(en.last) < s.Idle {
		return
	}
	en.c, en.e, en.timer = nil, nil, nil
	if en.release != nil {
		if err := en.release(); err != nil {
			s.logf("%s: %v", en.name, err)
			return
		}
	}
	s.logf("let %s go after %s without a request", en.name, s.Idle)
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
// when it names none, or the only one available of the kind whatever it names. It returns nil
// with the error's status, code and message.
func (s *Server) find(model string, kind catalog.Kind) (*entry, int, string, string) {
	list := s.entries()
	other := "/v1/embeddings"
	if kind == catalog.KindEmbed {
		other = "/v1/chat/completions"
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
		if p := s.pick(model); p != "" {
			en = byName(p)
		}
	}
	if en != nil {
		switch {
		case en.kind != kind:
			return nil, http.StatusBadRequest, "model_not_found", fmt.Sprintf("%s is not a %s model: use %s", en.name, kind, other)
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
		return nil, http.StatusNotFound, "model_not_found", fmt.Sprintf("no %s model is loaded: add one to --model (hwnpu-chat list shows them)", kind)
	case 1:
		return only, 0, "", ""
	}
	if model == "" {
		return nil, http.StatusNotFound, "model_not_found", fmt.Sprintf("name the %s model: one of %s", kind, strings.Join(names, ", "))
	}
	return nil, http.StatusNotFound, "model_not_found", fmt.Sprintf("no %s model %q: the model is one of %s", kind, model, strings.Join(names, ", "))
}

// defaultOf is the model of the kind a request that names none goes to: DefaultChat or
// DefaultEmbed, else the first loaded for good (nil for none).
func (s *Server) defaultOf(kind catalog.Kind) *entry {
	name := s.DefaultChat
	if kind == catalog.KindEmbed {
		name = s.DefaultEmbed
	}
	for _, en := range s.entries() {
		if en.kind == kind && en.available() && (name != "" && en.named(name) || name == "" && en.pinned) {
			return en
		}
	}
	return nil
}

// SetDefault makes the model named (as a request names one) the default of its kind
// (DefaultChat or DefaultEmbed).
func (s *Server) SetDefault(name string) error {
	for _, kind := range []catalog.Kind{catalog.KindChat, catalog.KindEmbed} {
		en, code, _, msg := s.find(name, kind)
		if en == nil && code == http.StatusNotFound && strings.Contains(msg, "not available") {
			return fmt.Errorf("%s", msg)
		}
		if en == nil || (!en.named(name) && !en.named(s.pick(name))) {
			continue
		}
		if kind == catalog.KindChat {
			s.DefaultChat = en.name
		} else {
			s.DefaultEmbed = en.name
		}
		return nil
	}
	return fmt.Errorf("no model %q to make the default (hwnpu-chat list shows them)", name)
}
