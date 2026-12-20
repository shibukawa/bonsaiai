// Package openai serves an app's text models with the OpenAI API, as an http.Handler for the
// app to serve or to mount in a server of its own (bonsaiai-server serves it, bonsaiai-agent opencode runs it):
//
//	GET  /v1/models            the models: those loaded, those loaded at their first request,
//	                           and those not available here (not downloaded, not prepared)
//	POST /v1/chat/completions  the chat models (text.Chat, and translation models), streamed with
//	                           server-sent events or not, with tools and response_format
//	POST /v1/responses         the chat models with the Responses API (responses.go)
//	POST /v1/completions       a chat model continuing a text, without its chat format
//	                           (completions.go)
//	POST /v1/embeddings        the embedding models (text.Embed)
//	POST /v1/audio/transcriptions, /v1/audio/translations
//	                           the transcription models (speech.Transcribe; audio.go)
//	POST /v1/audio/speech      the speech models (speech.Speak; audio.go)
//	POST /v1/images/generations, /v1/images/edits
//	                           the picture models (imagegen.Generate; images.go)
//	GET  /health               ok
//
// A request goes to the model of its endpoint's kind that its model field names (its name, or
// a use or a family of the definitions that picks it here), to the default of the kind when it
// names none (Defaults; OpenAI's own names of a kind, whisper-1, tts-1, dall-e-3, gpt-image-1, name it too), or to the only one available of that kind whatever it
// names. A model of Others is loaded at the first request that names it, and let go after Idle
// without one; a model that is not available is listed with "available": false and why, and a
// request that names it is refused (404, model_not_available).
//
// Of the chat completions' fields it reads messages (with image_url and input_audio parts for
// the models that read images and audio, tool_calls and tool messages), tools and tool_choice
// (none drops the tools), stream and stream_options.include_usage, max_tokens and
// max_completion_tokens (none: until the cache is full), temperature, top_p, top_k,
// repetition_penalty, seed, stop, reasoning_effort (none, minimal and low turn the thinking off,
// medium and high on), response_format (json_object, json_schema: the answer is checked, not
// constrained, text.Format) and chat_template_kwargs (enable_thinking, preserve_thinking, and a
// translation model's target_lang, source_lang, form, context and glossary), and modalities and
// audio for an answer spoken too (chataudio.go). Of the embeddings'
// it reads input (a string or a list of them), encoding_format (float or base64), dimensions (the
// model's only), and two fields of other embedding APIs: input_type (query, search_query;
// document, search_document, passage) and truncate.
package openai

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/speech"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/chatwire"
)

// Server serves chat and embedding models with the OpenAI API. Each model runs one request at a
// time; the others wait.
type Server struct {
	// Chats and Embedders are the models loaded for good.
	Chats     []*text.Chatter
	Embedders []*text.Embedder
	// Others are the models listed besides them (Model): loaded at the first request that names
	// one, or not available.
	Others []Model
	// Idle is how long a model of Others is kept loaded without a request (0: for good).
	Idle time.Duration
	// Defaults name the model of each kind a request that names none goes to (none: the first
	// of Chats or Embedders, else of the models kept, else the one the kind's use picks here).
	Defaults map[catalog.Kind]string
	// Think is whether a chat model thinks before it answers when a request does not say
	// (reasoning_effort, chat_template_kwargs.enable_thinking); nil for each model's own
	// (text.Chatter.Thinks).
	Think *bool
	// ThinkBudget is the most tokens a model thinks before it is made to answer, as
	// text.ChatOptions takes it (0: 1024; below 0: no limit).
	ThinkBudget int
	// Sampling is the sampling of requests that do not say (nil: each model's own,
	// text.Chatter.Sampling).
	Sampling *text.Sampling
	// Log receives a line per request (nil for none).
	Log io.Writer
	// Dump, when set, is a directory that receives each chat request, its prompt and the
	// generated text (ID.json), for finding out what a client sends.
	Dump string
	// Catalog is the definitions a request's model is looked up in when it names none of the
	// models served (a use or a family names the model it picks here, Catalog.Find), and those
	// of the embedding models' features; Load sets it (Runtime.Catalog). nil: the models' names
	// alone.
	Catalog *ai.Catalog

	n      atomic.Int64
	once   sync.Once
	list   []*entry // entries
	closed atomic.Bool
	stored responses // the responses kept for previous_response_id
	images pictures  // the pictures kept for the URLs of /v1/images
}

// Load is the Server of the uses' models in rt, loaded now (Use.Get).
func Load(ctx context.Context, rt *ai.Runtime, chats []ai.Use[*text.Chatter], embedders []ai.Use[*text.Embedder]) (*Server, error) {
	s := &Server{}
	for _, u := range chats {
		c, err := u.Get(ctx, rt)
		if err != nil {
			return nil, err
		}
		s.Chats = append(s.Chats, c)
	}
	for _, u := range embedders {
		e, err := u.Get(ctx, rt)
		if err != nil {
			return nil, err
		}
		s.Embedders = append(s.Embedders, e)
	}
	cat, err := rt.Catalog()
	if err != nil {
		return nil, err
	}
	s.Catalog = cat
	return s, nil
}

// Handler returns the API's routes, and GET /health (ai/server.New serves them with API keys
// and CORS).
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	s.Mount(mux)
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "ok\n") })
	return mux
}

// Open are the paths served without an API key: the pictures kept for their URLs, whose names
// are random (a browser's <img> sends no key).
var Open = []string{"/v1/images/files/"}

// Mount puts the API's routes on mux.
func (s *Server) Mount(mux *http.ServeMux) {
	mux.HandleFunc("GET /v1/models", s.models)
	mux.HandleFunc("POST /v1/chat/completions", s.chatCompletions)
	mux.HandleFunc("POST /v1/responses", s.responses)
	mux.HandleFunc("GET /v1/responses/{id}", s.getResponse)
	mux.HandleFunc("POST /v1/completions", s.completions)
	mux.HandleFunc("POST /v1/embeddings", s.embeddings)
	mux.HandleFunc("POST /v1/audio/transcriptions", s.transcriptions)
	mux.HandleFunc("POST /v1/audio/translations", s.translations)
	mux.HandleFunc("POST /v1/audio/speech", s.speech)
	mux.HandleFunc("POST /v1/images/generations", s.generations)
	mux.HandleFunc("POST /v1/images/edits", s.edits)
	mux.HandleFunc("GET /v1/images/files/{name}", s.imageFile)
}

// ServeHTTP serves the API (Handler).
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) { s.Handler().ServeHTTP(w, r) }

// models lists the models: with their kind and features, whether they are available and loaded,
// and what the loaded ones take.
func (s *Server) models(w http.ResponseWriter, r *http.Request) {
	data := []map[string]any{}
	defaults := map[*entry]bool{}
	for _, k := range Kinds {
		if d := s.defaultOf(k); d != nil {
			defaults[d] = true
		}
	}
	for _, en := range s.entries() {
		v := en.loaded()
		m := map[string]any{"id": en.name, "object": "model", "created": 0, "owned_by": "bonsaiai", "kind": en.kind,
			"capabilities": append([]string{}, en.features...), "available": en.available(), "loaded": v != nil}
		switch {
		case !en.available():
			m["status"] = "not available: " + en.why
		case v != nil:
			m["status"] = "loaded"
		default:
			m["status"] = "loaded at its first request"
		}
		if defaults[en] {
			m["default"] = true
		}
		switch x := v.(type) {
		case chatter:
			in := []string{"text"}
			if x.Images() {
				in = append(in, "image")
			}
			if x.Audio() {
				in = append(in, "audio")
			}
			m["context_length"] = x.Context()
			m["architecture"] = map[string]any{"input_modalities": in, "output_modalities": []string{"text"}}
		case embedder:
			m["context_length"], m["dimensions"] = x.MaxTokens(), x.Dim()
		case speaker:
			m["sample_rate"] = x.Rate()
		case imager:
			m["sizes"] = sizeNames(x.Sizes())
			if x.Edits() {
				m["edit_sizes"] = sizeNames(x.EditSizes())
			}
		}
		data = append(data, m)
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
}

// generation are the fields of the requests that generate (chat completions, responses,
// completions) that say how the tokens are drawn; the zero value of each is the server's.
type generation struct {
	Temperature       *float64        `json:"temperature"`
	TopP              *float64        `json:"top_p"`
	TopK              *int            `json:"top_k"`
	RepetitionPenalty *float64        `json:"repetition_penalty"`
	Seed              uint64          `json:"seed"`
	Stop              json.RawMessage `json:"stop"`
}

type chatRequest struct {
	Model         string            `json:"model"`
	Messages      []message         `json:"messages"`
	Tools         []json.RawMessage `json:"tools"`
	ToolChoice    json.RawMessage   `json:"tool_choice"`
	Stream        bool              `json:"stream"`
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	MaxTokens           int `json:"max_tokens"`
	MaxCompletionTokens int `json:"max_completion_tokens"`
	generation
	ReasoningEffort string `json:"reasoning_effort"`
	// Modalities and Audio ask for the answer spoken too (chataudio.go)
	Modalities     []string   `json:"modalities"`
	Audio          *chatAudio `json:"audio"`
	ResponseFormat *struct {
		Type       string `json:"type"`
		JSONSchema *struct {
			Schema json.RawMessage `json:"schema"`
		} `json:"json_schema"`
	} `json:"response_format"`
	ChatTemplateKwargs struct {
		EnableThinking   *bool `json:"enable_thinking"`
		PreserveThinking bool  `json:"preserve_thinking"`
		// a translation model's (PLaMo 3's)
		TargetLang string `json:"target_lang"`
		SourceLang string `json:"source_lang"`
		Form       string `json:"form"`
		Context    string `json:"context"`
		Glossary   []struct {
			Source string `json:"source"`
			Target string `json:"target"`
		} `json:"glossary"`
	} `json:"chat_template_kwargs"`
}

// thinks decides whether model c thinks before it answers: the server's default (Think), else
// the model's own, then what the request asks: its reasoning effort (none, minimal and low turn
// the thinking off, medium and high on), then enable ("" and nil for not said).
func (s *Server) thinks(c chatter, effort string, enable *bool) bool {
	think := c.Thinks()
	if s.Think != nil {
		think = *s.Think
	}
	switch effort {
	case "none", "minimal", "low":
		// A small model thinks at length whatever it is asked; the side tasks of agents
		// (titles) ask for little thinking and want the answer.
		think = false
	case "medium", "high":
		think = true
	}
	if enable != nil {
		think = *enable
	}
	return think
}

// generating are the options of a request that generates: its sampling and stop texts, at most
// maxTokens tokens (0: until the cache is full), thinking or not.
func (s *Server) generating(c chatter, g generation, maxTokens int, think bool) (text.ChatOptions, error) {
	o := text.ChatOptions{Think: &think, ThinkBudget: s.ThinkBudget, Seed: g.Seed, MaxTokens: text.Unlimited}
	if o.Seed == 0 {
		o.Seed = rand.Uint64() // drawn here so that the response and the log tell it
	}
	if maxTokens > 0 {
		o.MaxTokens = maxTokens
	}
	sm := text.DefaultSampling
	if c != nil {
		sm = c.Sampling()
	}
	if s.Sampling != nil {
		sm = *s.Sampling
	}
	if g.Temperature != nil {
		sm.Temperature = *g.Temperature
	}
	if g.TopP != nil {
		sm.TopP = *g.TopP
	}
	if g.TopK != nil {
		sm.TopK = *g.TopK
	}
	if g.RepetitionPenalty != nil {
		sm.Repetition = *g.RepetitionPenalty
	}
	o.Sampling = &sm
	if len(g.Stop) > 0 && string(g.Stop) != "null" {
		var one string
		if json.Unmarshal(g.Stop, &one) == nil {
			o.Stop = []string{one}
		} else if err := json.Unmarshal(g.Stop, &o.Stop); err != nil {
			return o, errors.New("stop is neither a string nor a list of strings")
		}
	}
	return o, nil
}

// tools are the tools of a request, unless its tool_choice is none.
func tools(raws []json.RawMessage, choice json.RawMessage) ([]text.Tool, error) {
	if string(choice) == `"none"` {
		return nil, nil
	}
	var out []text.Tool
	for _, raw := range raws {
		t, err := text.ParseTool(raw)
		if err != nil {
			return nil, err
		}
		out = append(out, t)
	}
	return out, nil
}

// format is the text.Format of a response format's type and schema (nil for text).
func format(typ string, schema json.RawMessage) (*text.Format, error) {
	switch typ {
	case "", "text":
		return nil, nil
	case "json_object":
		return &text.Format{}, nil
	case "json_schema":
		return &text.Format{Schema: schema}, nil
	}
	return nil, fmt.Errorf("the response format %q is neither text, json_object nor json_schema", typ)
}

// options are the chat completions request's ChatOptions.
func (s *Server) options(c chatter, req *chatRequest, think bool) (text.ChatOptions, error) {
	o, err := s.generating(c, req.generation, max(req.MaxTokens, req.MaxCompletionTokens), think)
	if err != nil {
		return o, err
	}
	if req.MaxCompletionTokens > 0 {
		o.MaxTokens = req.MaxCompletionTokens
	}
	o.KeepThinking = req.ChatTemplateKwargs.PreserveThinking
	if o.Tools, err = tools(req.Tools, req.ToolChoice); err != nil {
		return o, err
	}
	if f := req.ResponseFormat; f != nil {
		var schema json.RawMessage
		if f.JSONSchema != nil {
			schema = f.JSONSchema.Schema
		}
		if o.Format, err = format(f.Type, schema); err != nil {
			return o, err
		}
	}
	k := req.ChatTemplateKwargs
	o.Translation = &text.TranslateOptions{To: k.TargetLang, From: k.SourceLang, Form: k.Form, Context: k.Context}
	for _, g := range k.Glossary {
		o.Translation.Glossary = append(o.Translation.Glossary, text.Pair{Source: g.Source, Target: g.Target})
	}
	return o, nil
}

// readJSON reads a request's body into v, and answers 400 when it is not that JSON.
func readJSON(w http.ResponseWriter, r *http.Request, v any) ([]byte, bool) {
	body, err := io.ReadAll(r.Body)
	if err == nil {
		err = json.Unmarshal(body, v)
	}
	if err != nil {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return nil, false
	}
	return body, true
}

// use is the model of the kind a request names, loaded and counted as in use until s.done; on
// false the error is answered.
func (s *Server) use(w http.ResponseWriter, r *http.Request, model string, kind catalog.Kind) (*entry, any, bool) {
	en, code, ecode, msg := s.find(model, kind)
	if en == nil {
		apiError(w, code, "invalid_request_error", ecode, msg)
		return nil, nil, false
	}
	v, err := s.acquire(r.Context(), en)
	if err != nil {
		if r.Context().Err() == nil {
			apiError(w, http.StatusServiceUnavailable, "server_error", "model_not_loaded", fmt.Sprintf("%s could not be loaded: %v", en.name, err))
		}
		return nil, nil, false
	}
	return en, v, true
}

// as is a model loaded as the kind it was asked for, or the error answered (a Model's Load
// that returned another).
func as[T any](w http.ResponseWriter, en *entry, v any) (T, bool) {
	t, ok := v.(T)
	if !ok {
		apiError(w, http.StatusInternalServerError, "server_error", "", fmt.Sprintf("%s was loaded as %T, not a %s model", en.name, v, en.kind))
	}
	return t, ok
}

// count is the tokens of the request's prompt; on false the error is answered (a template that
// refuses the conversation, an image or a clip the model does not read).
func count(w http.ResponseWriter, r *http.Request, c chatter, msgs []text.Message, o text.ChatOptions) (int, bool) {
	n, err := c.Count(r.Context(), msgs, o)
	if err != nil {
		code, typ := http.StatusBadRequest, "invalid_request_error"
		if errors.Is(err, chatwire.ErrClosed) || r.Context().Err() != nil {
			code, typ = http.StatusInternalServerError, "server_error"
		}
		apiError(w, code, typ, "", err.Error())
		return 0, false
	}
	return n, true
}

// replyError is the status, type and code of an error of Reply.
func replyError(err error) (int, string, string) {
	var bad *text.FormatError
	switch {
	case errors.Is(err, text.ErrContext):
		return http.StatusBadRequest, "invalid_request_error", "context_length_exceeded"
	case errors.As(err, &bad):
		return http.StatusInternalServerError, "server_error", "response_format_failed"
	}
	return http.StatusInternalServerError, "server_error", ""
}

// finished logs how an answer went, and dumps the request (Dump).
func (s *Server) finished(id string, c chatter, body []byte, a text.Answer) {
	stats := a.Stats
	if s.Dump != "" {
		b, _ := json.MarshalIndent(map[string]any{"request": json.RawMessage(body), "prompt": a.Prompt, "generated": a.Raw, "stats": stats}, "", " ")
		if err := os.WriteFile(filepath.Join(s.Dump, id+".json"), b, 0o644); err != nil {
			s.logf("%s: %v", id, err)
		}
	}
	looped := ""
	if stats.Looped {
		looped = " (stopped repeating itself)"
	}
	if stats.ThinkCut {
		looped += fmt.Sprintf(" (thinking cut at %d tokens)", s.ThinkBudget)
	}
	if stats.ThinkLooped {
		looped += " (thinking cut going round in circles)"
	}
	if stats.Drafted > 0 {
		looped += fmt.Sprintf(" (%d of %d drafts accepted, %d calls)", stats.Accepted, stats.Drafted, stats.Calls)
	}
	if stats.Cache > 0 && stats.Cache < c.Context() {
		looped += fmt.Sprintf(" (cache %d)", stats.Cache)
	}
	if stats.Restored > 0 {
		looped += fmt.Sprintf(" (%d tokens from the prompt store)", stats.Restored)
	}
	s.logf("%s: prompt %d tokens (%d reused) in %.1fs, %d tokens in %.1fs (%.1f ms/token), %s%s",
		id, stats.Prompt, stats.Reused, stats.Prefill.Seconds(), stats.Generated, stats.Decode.Seconds(),
		float64(stats.Decode.Milliseconds())/float64(max(stats.Generated, 1)), a.Finish, looped)
}

// stream starts an answer of server-sent events, and returns its flush.
func stream(w http.ResponseWriter) func() {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	rc := http.NewResponseController(w)
	return func() { rc.Flush() }
}

func (s *Server) chatCompletions(w http.ResponseWriter, r *http.Request) {
	var req chatRequest
	body, ok := readJSON(w, r, &req)
	if !ok {
		return
	}
	en, v, ok := s.use(w, r, req.Model, catalog.KindChat)
	if !ok {
		return
	}
	defer s.done(en)
	c, ok := as[chatter](w, en, v)
	if !ok {
		return
	}
	if len(req.Messages) == 0 {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", "messages is empty")
		return
	}
	o, err := s.options(c, &req, s.thinks(c, req.ReasoningEffort, req.ChatTemplateKwargs.EnableThinking))
	if err != nil {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", err.Error())
		return
	}
	msgs := make([]text.Message, len(req.Messages))
	for i, m := range req.Messages {
		msgs[i] = m.message()
	}
	msgs = s.keepMedia(msgs)
	n, ok := count(w, r, c, msgs, o)
	if !ok {
		return
	}
	// the speech model of a spoken answer, taken before the answer is written (chataudio.go)
	voiced, ok := s.voicing(w, r, &req, c)
	if !ok {
		return
	}
	if voiced != nil && voiced.en != nil {
		defer s.done(voiced.en)
	}
	if voiced != nil && voiced.own {
		o.Speak = true // the model's own voice, made between its text
	}

	id := fmt.Sprintf("chatcmpl-%d-%d", time.Now().Unix(), s.n.Add(1))
	created := time.Now().Unix()
	// a long prompt on a large cache takes minutes before its first token
	s.logf("%s: %s, %d tokens of prompt, %d messages, %d tools, seed %d", id, c.Name(), n, len(req.Messages), len(o.Tools), o.Seed)
	chunk := func(delta map[string]any, finish any) map[string]any {
		return map[string]any{
			"id": id, "object": "chat.completion.chunk", "created": created, "model": c.Name(), "seed": o.Seed,
			"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}},
		}
	}
	var fn func(text.Delta) bool
	flush := func() {}
	if req.Stream {
		flush = stream(w)
		sse(w, chunk(map[string]any{"role": "assistant", "content": ""}, nil))
		flush()
		fn = func(d text.Delta) bool {
			if d.Reasoning != "" {
				sse(w, chunk(map[string]any{"reasoning_content": d.Reasoning}, nil))
			}
			if len(d.Audio) > 0 && voiced != nil {
				sse(w, chunk(map[string]any{"audio": map[string]any{"id": voiced.id, "data": base64.StdEncoding.EncodeToString(pcm16(speech.Audio{Samples: d.Audio, Rate: ownRate}))}}, nil))
			}
			switch {
			case d.Text != "" && voiced != nil:
				sse(w, chunk(map[string]any{"audio": map[string]any{"id": voiced.id, "transcript": d.Text}}, nil))
			case d.Text != "":
				sse(w, chunk(map[string]any{"content": d.Text}, nil))
			}
			flush()
			return true
		}
	}
	a, err := c.Reply(r.Context(), msgs, o, fn)
	var bad *text.FormatError
	if err != nil && !errors.As(err, &bad) {
		code, typ, ecode := replyError(err)
		s.logf("%s: %v", id, err)
		if req.Stream {
			sse(w, map[string]any{"error": map[string]any{"message": err.Error(), "type": typ, "code": ecode}})
			flush()
			return
		}
		apiError(w, code, typ, ecode, err.Error())
		return
	}
	s.finished(id, c, body, a)
	if bad != nil {
		s.logf("%s: %v", id, err)
		if req.Stream {
			sse(w, map[string]any{"error": map[string]any{"message": err.Error(), "type": "server_error", "code": "response_format_failed"}})
			flush()
			return
		}
		apiError(w, http.StatusInternalServerError, "server_error", "response_format_failed", err.Error())
		return
	}
	stats := a.Stats
	usage := map[string]any{
		"prompt_tokens": stats.Prompt, "completion_tokens": stats.Generated, "total_tokens": stats.Prompt + stats.Generated,
		"prompt_tokens_details": map[string]any{"cached_tokens": stats.Reused},
	}
	calls := toolCalls(a.ToolCalls)
	if !req.Stream {
		msg := map[string]any{"role": "assistant", "content": a.Text}
		if *o.Think {
			msg["reasoning_content"] = a.Reasoning
		}
		if len(calls) > 0 {
			msg["tool_calls"] = calls
		}
		if voiced != nil && voiced.own && len(a.Audio) > 0 {
			audio, err := ownAudio(voiced, a)
			if err != nil {
				apiError(w, http.StatusInternalServerError, "server_error", "", err.Error())
				return
			}
			s.logf("%s: %s's own voice, %.1f seconds of speech", voiced.id, c.Name(), float64(len(a.Audio))/float64(cmp.Or(a.AudioRate, ownRate)))
			msg["content"], msg["audio"] = nil, audio
		} else if voiced != nil && !voiced.own && strings.TrimSpace(a.Text) != "" {
			audio, err := s.spoken(r.Context(), voiced, a.Text)
			if err != nil {
				if r.Context().Err() == nil {
					s.logf("%s: %s: %v", id, voiced.en.name, err)
					apiError(w, http.StatusInternalServerError, "server_error", "", voiced.en.name+": "+err.Error())
				}
				return
			}
			msg["content"], msg["audio"] = nil, audio
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id": id, "object": "chat.completion", "created": created, "model": c.Name(), "seed": o.Seed,
			"choices": []map[string]any{{"index": 0, "message": msg, "finish_reason": a.Finish}},
			"usage":   usage,
		})
		return
	}
	if len(calls) > 0 {
		for i := range calls {
			calls[i]["index"] = i
		}
		sse(w, chunk(map[string]any{"tool_calls": calls}, nil))
	}
	if voiced != nil && voiced.own {
		s.logf("%s: %s's own voice, %.1f seconds of speech", voiced.id, c.Name(), float64(len(a.Audio))/float64(cmp.Or(a.AudioRate, ownRate)))
		sse(w, chunk(map[string]any{"audio": map[string]any{"id": voiced.id, "expires_at": time.Now().Add(time.Hour).Unix()}}, nil))
	} else if voiced != nil && strings.TrimSpace(a.Text) != "" {
		// the speech of each sentence as it is made
		seconds := 0.0
		err := s.speak(r.Context(), voiced, a.Text, func(au speech.Audio) error {
			seconds += float64(len(au.Samples)) / float64(max(au.Rate, 1))
			sse(w, chunk(map[string]any{"audio": map[string]any{"id": voiced.id, "data": base64.StdEncoding.EncodeToString(pcm16(au))}}, nil))
			flush()
			return nil
		})
		if err != nil {
			if r.Context().Err() == nil {
				s.logf("%s: %s: %v", id, voiced.en.name, err)
				sse(w, map[string]any{"error": map[string]any{"message": voiced.en.name + ": " + err.Error(), "type": "server_error"}})
				flush()
			}
			return
		}
		s.logf("%s: %s, %.1f seconds of speech", voiced.id, voiced.en.name, seconds)
		sse(w, chunk(map[string]any{"audio": map[string]any{"id": voiced.id, "expires_at": time.Now().Add(time.Hour).Unix()}}, nil))
	}
	sse(w, chunk(map[string]any{}, a.Finish))
	if req.StreamOptions.IncludeUsage {
		sse(w, map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": c.Name(), "seed": o.Seed, "choices": []any{}, "usage": usage})
	}
	io.WriteString(w, "data: [DONE]\n\n")
	flush()
}

// toolCalls are calls as the API writes them.
func toolCalls(tcs []text.ToolCall) []map[string]any {
	var out []map[string]any
	for _, tc := range tcs {
		fn := struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}{tc.Name, tc.Arguments}
		out = append(out, map[string]any{"id": tc.ID, "type": "function", "function": fn})
	}
	return out
}

type embedRequest struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	EncodingFormat string          `json:"encoding_format"`
	Dimensions     int             `json:"dimensions"`
	// InputType says whether the texts are search queries ("query", or "search_query") or what
	// is searched ("document", "search_document" or "passage"; the default, also for texts that
	// are not about search). Not in OpenAI's API; other embedding APIs name it so.
	InputType string `json:"input_type"`
	// Truncate cuts a text over the model's length instead of failing (as in text-embeddings-
	// inference).
	Truncate bool `json:"truncate"`
}

func (s *Server) embeddings(w http.ResponseWriter, r *http.Request) {
	var req embedRequest
	if _, ok := readJSON(w, r, &req); !ok {
		return
	}
	en, v, ok := s.use(w, r, req.Model, catalog.KindEmbed)
	if !ok {
		return
	}
	defer s.done(en)
	emb, ok := as[embedder](w, en, v)
	if !ok {
		return
	}
	var texts []string
	var one string
	if json.Unmarshal(req.Input, &one) == nil {
		texts = []string{one}
	} else if err := json.Unmarshal(req.Input, &texts); err != nil {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", "input is neither a string nor a list of strings (token ids are not taken)")
		return
	}
	if len(texts) == 0 {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", "input is empty")
		return
	}
	var query bool
	switch req.InputType {
	case "query", "search_query":
		query = true
	case "", "document", "search_document", "passage":
	default:
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", "input_type is neither query nor document: "+req.InputType)
		return
	}
	b64 := false
	switch req.EncodingFormat {
	case "base64":
		b64 = true
	case "", "float":
	default:
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", "encoding_format is neither float nor base64: "+req.EncodingFormat)
		return
	}
	if req.Dimensions != 0 && req.Dimensions != emb.Dim() {
		apiError(w, http.StatusBadRequest, "invalid_request_error", "", fmt.Sprintf("dimensions must be %d, the model's", emb.Dim()))
		return
	}

	id := fmt.Sprintf("embd-%d-%d", time.Now().Unix(), s.n.Add(1))
	t0 := time.Now()
	data := make([]map[string]any, len(texts))
	tokens, truncated := 0, 0
	for i, t := range texts {
		e, err := emb.Embed(r.Context(), t, text.EmbedOptions{Query: query, Truncate: req.Truncate})
		if err != nil {
			code, ecode := http.StatusBadRequest, ""
			switch {
			case errors.Is(err, text.ErrTooLong):
				ecode = "context_length_exceeded"
			case r.Context().Err() != nil:
				return
			case errors.Is(err, text.ErrEmpty):
			default:
				code = http.StatusInternalServerError
			}
			s.logf("%s: input %d: %v", id, i, err)
			typ := "invalid_request_error"
			if code == http.StatusInternalServerError {
				typ = "server_error"
			}
			apiError(w, code, typ, ecode, fmt.Sprintf("input %d: %v", i, err))
			return
		}
		tokens += e.Tokens
		if e.Truncated {
			truncated++
		}
		var v any = e.Vector
		if b64 {
			buf := make([]byte, 4*len(e.Vector))
			for j, x := range e.Vector {
				binary.LittleEndian.PutUint32(buf[4*j:], math.Float32bits(x))
			}
			v = base64.StdEncoding.EncodeToString(buf)
		}
		data[i] = map[string]any{"object": "embedding", "index": i, "embedding": v}
	}
	kind := "documents"
	if query {
		kind = "queries"
	}
	cut := ""
	if truncated > 0 {
		cut = fmt.Sprintf(", %d truncated", truncated)
	}
	s.logf("%s: %d %s, %d tokens in %.2fs%s", id, len(texts), kind, tokens, time.Since(t0).Seconds(), cut)
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list", "data": data, "model": emb.Name(),
		"usage": map[string]any{"prompt_tokens": tokens, "total_tokens": tokens},
	})
}

// keepMedia is msgs with the images and clips of all but the latest text.MaxMedia replaced by a
// note in their message's text (text.KeepMedia): a client such as OpenCode sends the whole
// conversation each time, and one that has gathered more than a prompt holds would be refused at
// every request from then on. The log says how many were left out.
func (s *Server) keepMedia(msgs []text.Message) []text.Message {
	kept, n := text.KeepMedia(msgs, text.MaxMedia)
	if n > 0 {
		s.logf("%d older images and clips of the conversation left out (a prompt holds %d)", n, text.MaxMedia)
	}
	return kept
}

func (s *Server) logf(format string, args ...any) {
	if s.Log != nil {
		fmt.Fprintf(s.Log, time.Now().Format("15:04:05 ")+format+"\n", args...)
	}
}

func sse(w io.Writer, v any) {
	b, _ := json.Marshal(v)
	fmt.Fprintf(w, "data: %s\n\n", b)
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

func apiError(w http.ResponseWriter, code int, typ, ecode, msg string) {
	e := map[string]any{"message": msg, "type": typ}
	if ecode != "" {
		e["code"] = ecode
	}
	writeJSON(w, code, map[string]any{"error": e})
}
