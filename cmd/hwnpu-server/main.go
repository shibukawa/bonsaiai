// hwnpu-server serves the NPU's models with the APIs of the cloud's services, for the programs
// written for them: the OpenAI API (ai/server/openai) for the chat and embedding models.
//
//	hwnpu-server                                   # LFM3-1.7B, and the other models listed
//	hwnpu-server -m LFM3-1.7B,plamo-embedding-1b --listen 127.0.0.1:8080
//	hwnpu-server --default Qwen3.5-0.8B --unload-after 30m
//
// The models of --model are made ready (downloaded and converted, as hwnpu-chat does) and loaded
// at the start, and kept. The other chat and embedding models of the definitions are listed too
// (--no-others: not): those ready here are loaded at the first request that names one and let
// go after --unload-after without a request; the others are listed as not available, with what
// they lack, and a request for one is refused (nothing is downloaded for a request: --model, or
// hwnpu-chat -m NAME, does that). A request that names no model goes to --default (a chat model
// and an embedding model), else to the first of each kind of --model.
//
//	GET  /v1/models            the models, whether each is available and loaded
//	POST /v1/chat/completions  the chat models
//	POST /v1/responses         the chat models with the Responses API (Codex CLI)
//	POST /v1/completions       a chat model continuing a text as it is
//	POST /v1/embeddings        the embedding models
//
// The models run in hwnpud (cmd/hwnpud) through the ai package, as hwnpu-chat's do: hwnpud makes
// them ready and runs them; two programs using the same model share one copy of it there. Where
// the models are and come from (HWNPU_CACHE, HWNPU_MODEL_SOURCE, ...) are hwnpud's. What goes on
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
	"github.com/shibukawa/hwnpu/ai"
	"github.com/shibukawa/hwnpu/ai/server/openai"
	"github.com/shibukawa/hwnpu/ai/text"
	"github.com/shibukawa/hwnpu/internal/aiensure"
	"github.com/shibukawa/hwnpu/internal/cache"
	"github.com/shibukawa/hwnpu/internal/catalog"
	"github.com/shibukawa/hwnpu/internal/chatcmd"
	"github.com/shibukawa/hwnpu/internal/console"
	shared "github.com/shibukawa/hwnpu/internal/store"
	"github.com/shibukawa/hwnpu/modelstore"
)

type cli struct {
	Listen      string        `default:"127.0.0.1:8080" placeholder:"ADDR" help:"The address to serve at."`
	Model       string        `short:"m" default:"LFM3-1.7B" placeholder:"NAME,..." help:"The models loaded at the start and kept, comma separated: names of hwnpu-chat list, uses or families (translate, plamo3translate:2b), Hugging Face repositories OWNER/NAME, or an export's directory (a leading /, . or ~: on AMD's NPU, one of tools/amd/iron_export_lm.py); made ready first when they are not here. Empty for none."`
	Default     string        `placeholder:"NAME,..." help:"The models a request that names none goes to, a chat model and an embedding model, comma separated: of --model, or others ready here (default: the first of each kind of --model)."`
	Others      bool          `default:"true" negatable:"" help:"Also list the other chat and embedding models of the definitions (hwnpu-chat list): those ready here are loaded at the first request that names one, the others are listed as not available."`
	UnloadAfter time.Duration `default:"10m" help:"Let a model loaded at a request go after this long without one (0: keep it); those of --model are kept."`
	Think       *bool         `negatable:"" help:"Let the chat models think before they answer when a request does not say (reasoning_effort, enable_thinking) (default: each model's definition)."`
	ThinkBudget int           `default:"1024" placeholder:"TOKENS" help:"Most tokens a model thinks before it is made to answer (0: no limit)."`
	Dump        string        `type:"path" placeholder:"DIR" help:"Write each chat request, its prompt and the generated text to this directory."`
	Backend     string        `enum:",coreai,intel,levelzero,openvino" default:"" help:"The NPU to convert for and run on: coreai (Apple's Neural Engine), levelzero or intel (Intel's NPU), openvino (default: HWNPU_BACKEND, else the NPU found)."`
	PromptCache string        `placeholder:"DIR" help:"Keep the prompts read on disk, so that a prompt beginning like an earlier one is not read again after a restart (default: prompts in the cache; \"off\" for none)."`
	Idle        time.Duration `default:"5m" help:"AMD's NPU: give the NPU's memory back after this long without a request and load the model again for the next one (0: never)."`
	Models      string        `placeholder:"FILES" help:"More definition files of models (models.yaml's form), comma separated."`
	Yes         bool          `name:"yes-download" help:"Make the models of --model ready without asking on a terminal."`
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	var c cli
	k := kong.Parse(&c, kong.Name("hwnpu-server"),
		kong.Description("The NPU's models with the APIs of the cloud's services: the OpenAI API for the chat and embedding models."),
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

// backend sets HWNPU_BACKEND to the NPU --backend names, as hwnpu-chat does: on a Mac Core AI,
// which hwnpud checks for.
func (c *cli) backend(ctx context.Context) error {
	name := c.Backend
	if name == "" {
		name = strings.TrimSpace(os.Getenv("HWNPU_BACKEND"))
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
	return os.Setenv("HWNPU_BACKEND", name)
}

// isPath reports whether --model names a directory (an export) rather than a model of the
// definitions or a repository: a leading /, . or ~, or more than one / (OWNER/NAME is a
// repository), as hwnpu-chat's --model.
func isPath(name string) bool {
	return strings.HasPrefix(name, "/") || strings.HasPrefix(name, ".") || strings.HasPrefix(name, "~") ||
		strings.Count(name, "/") > 1 || strings.Contains(name, `\`)
}

// export is the definition of an export of tools/amd/iron_export_lm.py, for AMD's NPU: a model
// like the one of the definitions it was exported from (else LFM3-1.7B), named by its directory,
// as hwnpu-chat runs one.
func export(cat *ai.Catalog, name string) (ai.Definition, error) {
	dir := name
	if dir == "~" || strings.HasPrefix(dir, "~/") {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, dir[1:])
	}
	dir, _ = filepath.Abs(dir)
	if _, err := os.Stat(filepath.Join(dir, "manifest.json")); err != nil {
		return ai.Definition{}, fmt.Errorf("%s is not an export of tools/amd/iron_export_lm.py (no manifest.json)", name)
	}
	like := "LFM3-1.7B"
	if b, _, ok := strings.Cut(filepath.Base(dir), ".amd-npu2"); ok {
		if m, err := cat.Find(b, text.Chat(b)); err == nil && m.Kind == string(catalog.KindChat) {
			like = m.Name
		}
	}
	return ai.Definition{Name: strings.Map(func(r rune) rune {
		if strings.ContainsRune(":/\\ ", r) {
			return '_'
		}
		return r
	}, filepath.Base(dir)), Like: like, About: "the export " + dir, Programs: map[string][]string{"iron": {dir}}}, nil
}

// use is the use of the model name means for u's role, and the definitions it needs (a Hugging
// Face repository the definitions do not have).
func use[T io.Closer](st ai.Store, cat *ai.Catalog, u ai.Use[T]) (ai.Use[T], []ai.Definition, error) {
	return aiensure.ResolveUse(cat, u, aiensure.ResolveOptions{
		ListCommand: "hwnpu-chat list",
		List: func(w io.Writer, kind string) error {
			return chatcmd.List(context.Background(), st, w, chatcmd.ListRequest{Kinds: []string{kind}})
		},
	}, nil)
}

func (c *cli) run(ctx context.Context) error {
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
		defs   []ai.Definition
	)
	served := map[string]bool{}
	for _, name := range split(c.Model) {
		if isPath(name) {
			d, err := export(cat, name)
			if err != nil {
				return err
			}
			u := text.Chat(d.ID())
			chats, defs, served[strings.ToLower(d.Like)] = append(chats, u), append(defs, d), true
			continue
		}
		if m, err := cat.Find(name, text.Embed(name)); err == nil && m.Kind == string(catalog.KindEmbed) {
			u, d, err := use(st, cat, text.Embed(name))
			if err != nil {
				return err
			}
			embeds, defs, served[strings.ToLower(u.Name())] = append(embeds, u), append(defs, d...), true
			continue
		}
		u, d, err := use(st, cat, text.Chat(name))
		if err != nil {
			return err
		}
		chats, defs, served[strings.ToLower(u.Name())] = append(chats, u), append(defs, d...), true
	}
	st.Definitions = defs
	app := ai.NewApp("hwnpu-server")
	for _, u := range chats {
		app.Use(u)
	}
	for _, u := range embeds {
		app.Use(u)
	}
	app.Store = st
	var rt *ai.Runtime
	var others []openai.Model
	if c.Others {
		others = otherModels(ctx, st, cat, served, app, &rt)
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
	s.ThinkBudget = c.ThinkBudget
	if s.ThinkBudget <= 0 {
		s.ThinkBudget = -1
	}
	for _, name := range split(c.Default) {
		if err := s.SetDefault(name); err != nil {
			return fmt.Errorf("--default: %w", err)
		}
	}
	return serve(ctx, s, c.Listen)
}

// serve serves s at addr until ctx ends: the requests at hand finish their step, and Shutdown
// waits for their handlers before the models are let go.
func serve(ctx context.Context, s *openai.Server, addr string) error {
	base, cancelReqs := context.WithCancel(context.Background())
	defer cancelReqs()
	srv := &http.Server{Addr: addr, Handler: s.Handler(), BaseContext: func(net.Listener) context.Context { return base }}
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

// otherModels are the chat and embedding models of the definitions besides those served (by
// their lowercase names), as the server lists them: those ready here (Plan) are registered in
// app and loaded on *rt when asked for; the others say what they lack. A model in development
// is listed only when it is ready.
func otherModels(ctx context.Context, st ai.Store, cat *ai.Catalog, served map[string]bool, app *ai.App, rt **ai.Runtime) []openai.Model {
	var out []openai.Model
	for _, m := range cat.OfKind(string(catalog.KindChat), string(catalog.KindEmbed)) {
		if served[strings.ToLower(m.Name)] {
			continue
		}
		om := openai.Model{Name: m.Name, Kind: catalog.Kind(m.Kind), Features: m.Features}
		chat, embed := text.Chat(m.Name), text.Embed(m.Name)
		var u ai.Requirement = chat
		if om.Kind == catalog.KindEmbed {
			u = embed
		}
		pa := ai.NewApp("hwnpu-server", u)
		pa.Store = st
		p, err := pa.Plan(ctx)
		switch {
		case err != nil:
			om.Why = err.Error()
		case !p.Ready():
			om.Why = "not prepared here (hwnpu-server -m " + m.Name + " prepares it)"
			if b := p.DownloadBytes(); b > 0 {
				om.Why = fmt.Sprintf("not downloaded (about %s; hwnpu-server -m %s downloads and prepares it)", cache.FormatSize(b), m.Name)
			}
		}
		if om.Why != "" {
			if !m.Develop {
				out = append(out, om)
			}
			continue
		}
		app.Use(u)
		if om.Kind == catalog.KindChat {
			om.Chat = func(ctx context.Context) (*text.Chatter, error) { return chat.Get(ctx, *rt) }
			om.Release = func() error { return chat.Release(*rt) }
		} else {
			om.Embed = func(ctx context.Context) (*text.Embedder, error) { return embed.Get(ctx, *rt) }
			om.Release = func() error { return embed.Release(*rt) }
		}
		out = append(out, om)
	}
	return out
}
