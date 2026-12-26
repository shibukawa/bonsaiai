// bonsaiai-server serves the NPU's models with the APIs of the cloud's services, for the programs
// written for them: the OpenAI API (ai/server/openai) for the chat and embedding models, the
// transcription and speech models (bonsaiai-audio's transcribe and tts) and the picture models
// (bonsaiai-image generate).
//
//	bonsaiai-server                                   # LFM3-1.7B, and the other models listed
//	bonsaiai-server -m LFM3-1.7B,plamo-embedding-1b --listen 127.0.0.1:8080
//	bonsaiai-server --default Qwen3.5-0.8B --unload-after 30m
//
// The models of --model are loaded at the start and kept; they are prepared first (bonsaiai models
// prepare), except on a builder, which makes them ready here as bonsaiai-chat does. The other models
// of these kinds of the definitions are listed too (--no-others: not): those ready here are
// loaded at the first request that names one and let go after --unload-after without a request;
// the others are listed as not available, with what they lack, and a request for one is refused
// (nothing is downloaded for a request: bonsaiai models prepare NAME does that). A request that names no model (or one of OpenAI's own:
// whisper-1, tts-1, dall-e-3, gpt-image-1, ...) goes to --default (a model of each kind), else to
// the first of the kind of --model, else to the one the kind's use picks here (transcribe,
// speech, image).
//
//	GET  /v1/models            the models, whether each is available and loaded
//	POST /v1/chat/completions  the chat models
//	POST /v1/responses         the chat models with the Responses API (Codex CLI)
//	POST /v1/completions       a chat model continuing a text as it is
//	POST /v1/embeddings        the embedding models
//	POST /v1/audio/transcriptions, /v1/audio/translations   the transcription models (WAV)
//	POST /v1/audio/speech      the speech models (WAV, PCM)
//	POST /v1/images/generations, /v1/images/edits          the picture models
//
// The models run in bonsaiaid (cmd/bonsaiaid) through the ai package, as bonsaiai-chat's do: bonsaiaid makes
// them ready and runs them; two programs using the same model share one copy of it there. Where
// the models are and come from (BONSAIAI_CACHE, BONSAIAI_MODEL_SOURCE, ...) are bonsaiaid's. What goes on
// is logged on standard error, a line per request. Ctrl-C (or SIGTERM) lets the requests at hand
// finish their step and stops.
package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/imagegen"
	"github.com/shibukawa/bonsaiai/ai/server"
	"github.com/shibukawa/bonsaiai/ai/server/openai"
	"github.com/shibukawa/bonsaiai/ai/speech"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/aiensure"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/chatcmd"
	"github.com/shibukawa/bonsaiai/internal/console"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	"github.com/shibukawa/bonsaiai/modelstore"
)

type cli struct {
	Listen      string        `default:"127.0.0.1:8080" placeholder:"ADDR" help:"The address to serve at. Another than the machine's own (127.0.0.1, localhost, ::1) wants --api-key, or --no-api-key."`
	APIKey      string        `name:"api-key" env:"BONSAIAI_SERVER_API_KEY" placeholder:"KEY,..." help:"API keys a request must carry one of (Authorization: Bearer KEY, as OpenAI's clients send their key; also x-api-key or api-key), comma separated (default: none asked for)."`
	APIKeyFile  string        `name:"api-key-file" type:"existingfile" placeholder:"FILE" help:"A file of API keys, one a line (# for a comment), with those of --api-key."`
	NoAPIKey    bool          `name:"no-api-key" help:"Serve at an address other than the machine's own without an API key: anyone who reaches it runs the models."`
	CORS        string        `name:"cors" placeholder:"ORIGINS" help:"The origins of the web pages that may call the API from a browser, comma separated (http://localhost:3000), or * for any (default: none)."`
	Model       string        `short:"m" default:"LFM3-1.7B" placeholder:"NAME,..." help:"The models loaded at the start and kept, comma separated: chat, embedding, transcription, speech or picture models of the definitions, uses or families (translate, transcribe, speech, image, plamo3translate:2b), Hugging Face repositories OWNER/NAME, or an export's directory (a leading /, . or ~: on AMD's NPU, one of tools/amd/iron_export_lm.py); made ready first when they are not here. Empty for none."`
	Default     string        `placeholder:"NAME,..." help:"The models a request that names none goes to, one of each kind, comma separated: of --model, or others ready here (default: the first of each kind of --model, else the one the kind's use picks)."`
	Others      bool          `default:"true" negatable:"" help:"Also list the other chat, embedding, transcription, speech and picture models of the definitions: those ready here are loaded at the first request that names one, the others are listed as not available."`
	UnloadAfter time.Duration `default:"10m" help:"Let a model loaded at a request go after this long without one (0: keep it); those of --model are kept."`
	Think       *bool         `negatable:"" help:"Let the chat models think before they answer when a request does not say (reasoning_effort, enable_thinking) (default: each model's definition)."`
	ThinkBudget int           `default:"1024" placeholder:"TOKENS" help:"Most tokens a model thinks before it is made to answer (0: no limit)."`
	Dump        string        `type:"path" placeholder:"DIR" help:"Write each chat request, its prompt and the generated text to this directory."`
	Backend     string        `enum:",coreai,intel,levelzero,openvino" default:"" help:"The NPU to convert for and run on: coreai (Apple's Neural Engine), levelzero or intel (Intel's NPU), openvino (default: BONSAIAI_BACKEND, else the NPU found)."`
	PromptCache string        `placeholder:"DIR" help:"Keep the prompts read on disk, so that a prompt beginning like an earlier one is not read again after a restart (default: prompts in the cache; \"off\" for none)."`
	Idle        time.Duration `default:"5m" help:"AMD's NPU: give the NPU's memory back after this long without a request and load the model again for the next one (0: never)."`
	Models      string        `placeholder:"FILES" help:"More definition files of models (models.yaml's form), comma separated."`
	Yes         bool          `name:"yes-download" help:"On a builder (a source written back to), make the models of --model that are not here ready without asking on a terminal; elsewhere they are prepared first (bonsaiai models prepare)."`
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	var c cli
	k := kong.Parse(&c, kong.Name("bonsaiai-server"),
		kong.Description("The NPU's models with the APIs of the cloud's services: the OpenAI API for the chat, embedding, transcription, speech and picture models."),
		kong.UsageOnError())
	console.RecordRun()
	err := c.run(ctx)
	shared.Wait(console.Log(os.Stderr))
	k.FatalIfErrorf(err)
}

func logw() io.Writer { return console.Log(os.Stderr) }

func split(s string) []string {
	var out []string
	for _, f := range strings.Split(s, ",") {
		if f = strings.TrimSpace(f); f != "" {
			out = append(out, f)
		}
	}
	return out
}

// backend sets BONSAIAI_BACKEND to the NPU --backend names, as bonsaiai-chat does: on a Mac Core AI,
// which bonsaiaid checks for.
func (c *cli) backend(ctx context.Context) error {
	name := c.Backend
	if name == "" {
		name = strings.TrimSpace(os.Getenv("BONSAIAI_BACKEND"))
	}
	if runtime.GOOS == "darwin" && (name == "" || name == "coreml" || name == "coreai") {
		name = "coreai"
		if err := chatcmd.Device(ctx, name); err != nil {
			return err
		}
	}
	if c.Backend == "" && name != "coreai" {
		return nil
	}
	return os.Setenv("BONSAIAI_BACKEND", name)
}

// isPath reports whether --model names a directory (an export) rather than a model of the
// definitions or a repository: a leading /, . or ~, or more than one / (OWNER/NAME is a
// repository), as bonsaiai-chat's --model.
func isPath(name string) bool {
	return strings.HasPrefix(name, "/") || strings.HasPrefix(name, ".") || strings.HasPrefix(name, "~") ||
		strings.Count(name, "/") > 1 || strings.Contains(name, `\`)
}

// export is the definition of an export of tools/amd/iron_export_lm.py, for AMD's NPU: a model
// like the one of the definitions it was exported from (else LFM3-1.7B), named by its directory,
// as bonsaiai-chat runs one.
func export(cat *ai.Catalog, name string) (ai.Definition, error) {
	dir := name
	if dir == "~" || strings.HasPrefix(dir, "~/") {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, dir[1:])
	}
	dir, _ = filepath.Abs(dir)
	_, err := os.Stat(filepath.Join(dir, "manifest.json"))
	if err != nil {
		_, err = os.Stat(filepath.Join(dir, "flm.json")) // an export for FastFlowLM's overlays (flmdec.F35File)
	}
	if err != nil {
		return ai.Definition{}, fmt.Errorf("%s is not an export of tools/amd/iron_export_lm.py or for FastFlowLM's overlays (no manifest.json or flm.json)", name)
	}
	like := "LFM3-1.7B"
	if b, _, ok := strings.Cut(filepath.Base(dir), ".amd-npu"); ok {
		if m, err := cat.Find(b, text.Chat(b)); err == nil && m.Kind == string(catalog.KindChat) {
			like = m.Name
		}
	}
	return ai.Definition{Name: strings.Map(func(r rune) rune {
		if strings.ContainsRune(":/\\ ", r) {
			return '_'
		}
		return r
	}, filepath.Base(dir)), Extends: like, About: "the export " + dir, Programs: map[string][]string{"iron": {dir}}}, nil
}

// use is the use of the model name means for u's role, and the definitions it needs (a Hugging
// Face repository the definitions do not have).
func use[T io.Closer](st ai.Store, cat *ai.Catalog, u ai.Use[T]) (ai.Use[T], []ai.Definition, error) {
	return aiensure.ResolveUse(cat, u, aiensure.ResolveOptions{
		ListCommand: "bonsaiai-chat models",
		List: func(w io.Writer, kind string) error {
			return chatcmd.List(context.Background(), st, w, chatcmd.ListRequest{Kinds: []string{kind}})
		},
	}, nil)
}

// keys are the API keys of --api-key and --api-key-file; an error for an address other than the
// machine's own with none, unless --no-api-key.
func (c *cli) keys() ([]string, error) {
	keys := split(c.APIKey)
	if c.APIKeyFile != "" {
		b, err := os.ReadFile(c.APIKeyFile)
		if err != nil {
			return nil, err
		}
		for _, line := range strings.Split(string(b), "\n") {
			if line = strings.TrimSpace(line); line != "" && !strings.HasPrefix(line, "#") {
				keys = append(keys, line)
			}
		}
	}
	if len(keys) == 0 && !c.NoAPIKey && !server.Loopback(c.Listen) {
		return nil, fmt.Errorf("--listen %s lets the network reach the models: give --api-key (or BONSAIAI_SERVER_API_KEY, --api-key-file), or --no-api-key to serve them to anyone", c.Listen)
	}
	return keys, nil
}

func (c *cli) run(ctx context.Context) error {
	keys, err := c.keys()
	if err != nil {
		return err
	}
	if err := c.backend(ctx); err != nil {
		return err
	}
	st := ai.Store{Models: modelstore.Options{Files: split(c.Models)}}
	cat, err := st.Catalog()
	if err != nil {
		return err
	}
	var (
		chats  []ai.Use[*text.Chatter]
		embeds []ai.Use[*text.Embedder]
		kept   []openai.Model // the speech and picture models of --model
		defs   []ai.Definition
		rt     *ai.Runtime
	)
	app := ai.NewApp("bonsaiai-server")
	served := map[string]bool{}
	for _, name := range split(c.Model) {
		if isPath(name) {
			d, err := export(cat, name)
			if err != nil {
				return err
			}
			u := text.Chat(d.ID())
			chats, defs, served[strings.ToLower(d.Base())] = append(chats, u), append(defs, d), true
			continue
		}
		kind := kindOf(cat, name)
		switch kind {
		case catalog.KindEmbed:
			u, d, err := use(st, cat, text.Embed(name))
			if err != nil {
				return err
			}
			embeds, defs, served[strings.ToLower(u.Name())] = append(embeds, u), append(defs, d...), true
		case catalog.KindChat:
			u, d, err := use(st, cat, text.Chat(name))
			if err != nil {
				return err
			}
			chats, defs, served[strings.ToLower(u.Name())] = append(chats, u), append(defs, d...), true
		default:
			m, d, err := resolve(st, cat, kind, name, app, &rt)
			if err != nil {
				return err
			}
			m.Keep = true
			kept, defs, served[strings.ToLower(m.Name)] = append(kept, m), append(defs, d...), true
		}
	}
	st.Definitions = defs
	for _, u := range chats {
		app.Use(u)
	}
	for _, u := range embeds {
		app.Use(u)
	}
	app.Store = st
	others := kept
	if c.Others {
		others = append(others, otherModels(ctx, st, cat, served, app, &rt)...)
	}
	// the models of --model are made ready (asking on a terminal), the others are ready already
	if err := aiensure.Ensure(ctx, app, aiensure.Options{Log: os.Stderr, Yes: c.Yes}); err != nil {
		return err
	}
	set := map[string]string{"idle": c.Idle.String(), "experts_key": "serve"}
	if c.PromptCache != "" {
		set["prompt_cache"] = c.PromptCache
	}
	rt, err = app.Open(ctx, ai.CompileOnLoad(), ai.WithLog(logw()), ai.LoadSettings("chat", set), ai.LoadSettings("translate", set))
	if err != nil {
		return err
	}
	defer rt.Close()
	s, err := openai.Load(ctx, rt, chats, embeds)
	if err != nil {
		return err
	}
	if rt.Target() != cache.AMDTarget {
		console.Prepared(logw())
	}
	defer s.Close()
	s.Others, s.Idle, s.Think, s.Log, s.Dump = others, c.UnloadAfter, c.Think, logw(), c.Dump
	if err := s.Preload(ctx); err != nil { // the speech and picture models of --model
		return err
	}
	s.ThinkBudget = c.ThinkBudget
	if s.ThinkBudget <= 0 {
		s.ThinkBudget = -1
	}
	for _, name := range split(c.Default) {
		if err := s.SetDefault(name); err != nil {
			return fmt.Errorf("--default: %w", err)
		}
	}
	h := server.New(server.Options{Keys: keys, Origins: split(c.CORS), Open: openai.Open}, s)
	if len(keys) > 0 {
		fmt.Fprintf(logw(), "requests carry one of %d API keys\n", len(keys))
	}
	return serve(ctx, s, h, c.Listen)
}

// serve serves s at addr until ctx ends: the requests at hand finish their step, and Shutdown
// waits for their handlers before the models are let go.
func serve(ctx context.Context, s *openai.Server, h http.Handler, addr string) error {
	base, cancelReqs := context.WithCancel(context.Background())
	defer cancelReqs()
	srv := &http.Server{Addr: addr, Handler: h, BaseContext: func(net.Listener) context.Context { return base }}
	done := make(chan struct{})
	go func() {
		defer close(done)
		<-ctx.Done()
		cancelReqs()
		sctx, scancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer scancel()
		if err := srv.Shutdown(sctx); err != nil {
			srv.Close()
		}
	}()
	var what []string
	for _, e := range s.Chats {
		what = append(what, fmt.Sprintf("%s (chat, context %d tokens)", e.Name(), e.Context()))
	}
	for _, e := range s.Embedders {
		what = append(what, fmt.Sprintf("%s (embeddings, up to %d tokens)", e.Name(), e.MaxTokens()))
	}
	n, ready := 0, 0
	for _, m := range s.Others {
		n++
		if m.Why == "" {
			ready++
		}
	}
	if n > 0 {
		what = append(what, fmt.Sprintf("%d other models (%d ready here, loaded when asked for)", n, ready))
	}
	if len(what) == 0 {
		what = []string{"no models"}
	}
	fmt.Fprintf(os.Stderr, "serving %s at http://%s/v1\n", strings.Join(what, ", "), addr)
	err := srv.ListenAndServe()
	if errors.Is(err, http.ErrServerClosed) {
		<-done
		return nil
	}
	return err
}

// kindOf is the kind of model name names: a model of the definitions, or a use or a family
// that picks one (transcribe, speech, image, translate, gemma4); else a chat model (a Hugging
// Face repository).
func kindOf(cat *ai.Catalog, name string) catalog.Kind {
	if m, ok := cat.Model(name); ok {
		return catalog.Kind(m.Kind)
	}
	for _, k := range openai.Kinds {
		u, _, _ := useOf(k, name)
		if m, err := cat.Find(name, u); err == nil && m.Kind == string(k) {
			return k
		}
	}
	return catalog.KindChat
}

// useOf is the use of a model of the kind named name, with how a server loads it on a Runtime
// and lets it go.
func useOf(kind catalog.Kind, name string) (ai.Requirement, func(context.Context, *ai.Runtime) (any, error), func(*ai.Runtime) error) {
	switch kind {
	case catalog.KindEmbed:
		u := text.Embed(name)
		return u, func(ctx context.Context, rt *ai.Runtime) (any, error) { return u.Get(ctx, rt) }, u.Release
	case catalog.KindTranscribe:
		u := speech.Transcribe(name)
		return u, func(ctx context.Context, rt *ai.Runtime) (any, error) { return u.Get(ctx, rt) }, u.Release
	case catalog.KindSpeech:
		u := speech.Speak(name)
		return u, func(ctx context.Context, rt *ai.Runtime) (any, error) { return u.Get(ctx, rt) }, u.Release
	case catalog.KindImage:
		u := imagegen.Generate(name)
		return u, func(ctx context.Context, rt *ai.Runtime) (any, error) { return u.Get(ctx, rt) }, u.Release
	}
	u := text.Chat(name)
	return u, func(ctx context.Context, rt *ai.Runtime) (any, error) { return u.Get(ctx, rt) }, u.Release
}

// resolve is the speech or picture model of --model that name names (a use or a family picks
// one for the machine), registered in app and loaded on *rt, with the definitions it needs.
func resolve(st ai.Store, cat *ai.Catalog, kind catalog.Kind, name string, app *ai.App, rt **ai.Runtime) (openai.Model, []ai.Definition, error) {
	var (
		model string
		defs  []ai.Definition
		err   error
	)
	switch kind {
	case catalog.KindTranscribe:
		var u ai.Use[*speech.Transcriber]
		u, defs, err = use(st, cat, speech.Transcribe(name))
		model = u.Name()
	case catalog.KindSpeech:
		var u ai.Use[*speech.Speaker]
		u, defs, err = use(st, cat, speech.Speak(name))
		model = u.Name()
	case catalog.KindImage:
		var u ai.Use[*imagegen.Generator]
		u, defs, err = use(st, cat, imagegen.Generate(name))
		model = u.Name()
	default:
		return openai.Model{}, nil, fmt.Errorf("%s is a %s model, which bonsaiai-server does not serve", name, kind)
	}
	if err != nil {
		return openai.Model{}, nil, err
	}
	u, load, release := useOf(kind, model)
	app.Use(u)
	m := openai.Model{Name: model, Kind: kind,
		Load:    func(ctx context.Context) (any, error) { return load(ctx, *rt) },
		Release: func() error { return release(*rt) }}
	if info, ok := cat.Model(model); ok {
		m.Features = info.Features
	}
	return m, defs, nil
}

// otherModels are the models of the definitions of the kinds served besides those of --model
// (by their lowercase names), as the server lists them: those ready here (Plan) are registered
// in app and loaded on *rt when asked for; the others say what they lack. A model in
// development is listed only when it is ready.
func otherModels(ctx context.Context, st ai.Store, cat *ai.Catalog, served map[string]bool, app *ai.App, rt **ai.Runtime) []openai.Model {
	var kinds []string
	for _, k := range openai.Kinds {
		kinds = append(kinds, string(k))
	}
	var out []openai.Model
	for _, m := range cat.OfKind(kinds...) {
		if served[strings.ToLower(m.Name)] {
			continue
		}
		om := openai.Model{Name: m.Name, Kind: catalog.Kind(m.Kind), Features: m.Features}
		u, load, release := useOf(om.Kind, m.Name)
		pa := ai.NewApp("bonsaiai-server", u)
		pa.Store = st
		p, err := pa.Plan(ctx)
		switch {
		case err != nil:
			om.Why = err.Error()
		case !p.Ready():
			om.Why = "not prepared here (bonsaiai models prepare " + m.Name + ")"
			if b := p.DownloadBytes(); b > 0 {
				om.Why = fmt.Sprintf("not downloaded (about %s; bonsaiai models prepare %s downloads and prepares it)", cache.FormatSize(b), m.Name)
			}
		}
		if om.Why != "" {
			if !m.Develop {
				out = append(out, om)
			}
			continue
		}
		app.Use(u)
		om.Load = func(ctx context.Context) (any, error) { return load(ctx, *rt) }
		om.Release = func() error { return release(*rt) }
		out = append(out, om)
	}
	return out
}
