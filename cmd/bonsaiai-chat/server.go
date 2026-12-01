package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/cli/konghelper"
	"github.com/shibukawa/bonsaiai/ai/server/openai"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/chatcmd"
	"github.com/shibukawa/bonsaiai/internal/console"
)

// serverFlags are the models a server runs and how they answer (serve, opencode).
type serverFlags struct {
	Model string `short:"m" default:"LFM3-1.7B" placeholder:"NAME,..." help:"The models to serve, comma separated: names of bonsaiai-chat models, uses or families (translate, plamo3translate:2b), Hugging Face repositories OWNER/NAME, or an export's directory (AMD: one chat model). A request goes to the model it names."`
	Dump  string `type:"path" placeholder:"DIR" help:"Write each chat request, its prompt and the generated text to this directory."`
	loadFlags
	convertFlags
	samplingFlags
	encoderFlags
	embedFlags
}

// server loads the models of --model into the OpenAI API's server (ai/server/openai), on the
// Runtime returned, which the caller closes (opencode; bonsaiai-server serves the API on its own).
func (f *serverFlags) server(ctx context.Context) (*openai.Server, *ai.Runtime, error) {
	st, cat, err := f.loadFlags.prepare(ctx)
	if err != nil {
		return nil, nil, err
	}
	var (
		chats  []ai.Use[*text.Chatter]
		embeds []ai.Use[*text.Embedder]
		defs   []ai.Definition
		kept   []chatModel
	)
	for _, name := range split(f.Model) {
		name = strings.TrimSpace(name)
		if !isPath(name) {
			if m, err := cat.Find(name, text.Embed(name)); err == nil && m.Kind == string(catalog.KindEmbed) {
				if len(embeds) > 0 && f.EmbedPackage != "" {
					return nil, nil, errors.New("--embed-package is for one embedding model; --model names several")
				}
				u, d, err := embedUse(st, cat, name, &f.embedFlags)
				if err != nil {
					return nil, nil, err
				}
				embeds, defs = append(embeds, u), append(defs, d...)
				continue
			}
		}
		if len(chats) > 0 && (f.Package != "" || f.Config != "" || f.Weights != "" || f.Tokenizer != "" || f.Vision != "" || f.AudioEncoder != "") {
			return nil, nil, errors.New("--package, --config, --weights, --tokenizer, --vision and --audio-encoder are for one chat model; --model names several")
		}
		cm, err := chatModelOf(st, cat, name, &f.convertFlags, &f.encoderFlags)
		if err != nil {
			return nil, nil, err
		}
		chats, defs, kept = append(chats, cm.chat), append(defs, cm.defs...), append(kept, cm)
	}
	st.Definitions = defs
	app := ai.NewApp("bonsaiai-chat")
	for _, u := range chats {
		app.Use(u)
	}
	for _, u := range embeds {
		app.Use(u)
	}
	app.Store = st
	rt, err := open(ctx, app, options(&f.loadFlags, &f.convertFlags, "serve")...)
	if err != nil {
		return nil, nil, err
	}
	s, err := openai.Load(ctx, rt, chats, embeds)
	if err != nil {
		rt.Close()
		return nil, nil, err
	}
	prepared(rt)
	for _, cm := range kept {
		cm.keep(ctx)
	}
	s.Think, s.ThinkBudget, s.Log, s.Dump = f.Think, f.budget(), logw(), f.Dump
	sm := f.sampling()
	s.Sampling = &sm
	return s, rt, nil
}

// OpenCodeCmd is "bonsaiai-chat opencode": the server on a free port from 30000 (or --listen), an
// OpenCode config for its chat models, and OpenCode on this terminal with the arguments after
// --; when it exits, so does the server.
type OpenCodeCmd struct {
	Args   []string `arg:"" optional:"" passthrough:"" help:"OpenCode's arguments (after --)."`
	Listen string   `placeholder:"ADDR" help:"The address to serve at (default: a free port of 127.0.0.1 from 30000)."`
	Bin    string   `default:"opencode" help:"The OpenCode command."`
	serverFlags
}

// Run serves and runs OpenCode, and exits with its code.
func (c *OpenCodeCmd) Run(ctx context.Context, stop context.CancelFunc) error {
	s, rt, err := c.server(ctx)
	if err != nil {
		return err
	}
	stop()
	code, err := openCode(s, c.Listen, openCodeDir(cache.Root()), c.Bin, c.openCodeArgs())
	rt.Close()
	if err != nil {
		return err
	}
	os.Exit(code)
	return nil
}

// openCodeArgs are the arguments for OpenCode, without the -- that kong keeps.
func (c *OpenCodeCmd) openCodeArgs() []string {
	if len(c.Args) > 0 && c.Args[0] == "--" {
		return c.Args[1:]
	}
	return c.Args
}

// SearchCmd is "bonsaiai-chat search": each text typed is a document kept for searching, and a text
// starting with ? is a query, which lists the documents most similar to it.
type SearchCmd struct {
	Model string `short:"m" default:"embedding" placeholder:"NAME" help:"The embedding model: a name of bonsaiai-chat models, embedding for the one picked for the machine's memory, or a Hugging Face repository OWNER/NAME."`
	loadFlags
	embedFlags
}

// Run loads the model and searches.
func (c *SearchCmd) Run(ctx context.Context, stop context.CancelFunc) error {
	st, cat, err := c.loadFlags.prepare(ctx)
	if err != nil {
		return err
	}
	u, defs, err := embedUse(st, cat, c.Model, &c.embedFlags)
	if err != nil {
		return err
	}
	st.Definitions = defs
	app := ai.NewApp("bonsaiai-chat", u)
	app.Store = st
	rt, err := open(ctx, app)
	if err != nil {
		return err
	}
	defer rt.Close()
	e, err := u.Get(ctx, rt)
	if err != nil {
		return err
	}
	stop()
	return search(e)
}

// search is the interactive search by embeddings.
func search(e *text.Embedder) error {
	type doc struct {
		text string
		v    []float32
	}
	var docs []doc
	console.Notef("%s: %d dimensions, up to %d tokens a text. Each input is a document to search; ?TEXT searches them, /list shows them, /reset clears them, /exit (or Ctrl-D) quits, /help lists the commands\n",
		e.Name(), e.Dim(), e.MaxTokens())
	ed := console.NewEditor("search")
	cs := commands{
		{names: []string{"list"}, about: "show the documents", run: func(string) bool {
			for i, d := range docs {
				fmt.Printf("%3d  %s\n", i+1, oneLine(d.text))
			}
			return false
		}},
		{names: []string{"reset", "clear", "new"}, about: "clear the documents", run: func(string) bool {
			docs = docs[:0]
			console.Notef("[documents cleared]\n")
			return false
		}},
		quitCommand(),
	}
	for {
		line, ok := read(ed)
		if !ok {
			return nil
		}
		if line == "" {
			continue
		}
		if handled, quit := cs.do(line); handled {
			if quit {
				return nil
			}
			continue
		}
		query := false
		if strings.HasPrefix(line, "?") || strings.HasPrefix(line, "？") {
			query = true
			line = strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(line, "?"), "？"))
		}
		r, err := e.Embed(context.Background(), line, text.EmbedOptions{Query: query, Truncate: true})
		if err != nil {
			printError(err)
			continue
		}
		cut := ""
		if r.Truncated {
			cut = fmt.Sprintf(", cut to %d", e.MaxTokens())
		}
		if !query {
			docs = append(docs, doc{line, r.Vector})
			console.Notef("[document %d: %d tokens%s in %.2fs]\n", len(docs), r.Tokens, cut, r.Took.Seconds())
			continue
		}
		if len(docs) == 0 {
			console.Notef("[no documents yet: type some first]\n")
			continue
		}
		order := make([]int, len(docs))
		sim := make([]float64, len(docs))
		for i, d := range docs {
			order[i], sim[i] = i, text.Cosine(r.Vector, d.v)
		}
		sort.SliceStable(order, func(a, b int) bool { return sim[order[a]] > sim[order[b]] })
		for _, i := range order[:min(len(order), 10)] {
			fmt.Printf("%.3f  %3d  %s\n", sim[i], i+1, oneLine(docs[i].text))
		}
		console.Notef("[query: %d tokens%s in %.2fs]\n", r.Tokens, cut, r.Took.Seconds())
	}
}

// oneLine shortens a text to one line of at most 60 characters for a list.
func oneLine(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > 60 {
		return string(r[:59]) + "…"
	}
	return s
}

// required are the models bonsaiai-chat runs when none is named: chat's and agent's --model
// (main_test checks they agree), which a bare "models prepare" makes ready.
var required = []string{"LFM3-1.7B"}

// ModelsCmd is "bonsaiai-chat models": the required model and every chat and embedding model of
// the definitions (models list), made ready ahead of their runs (prepare, download).
type ModelsCmd struct {
	Brief    ModelsBriefCmd      `cmd:"" default:"withargs" hidden:"" help:"A line a model: the required one and the optional ones, their tags, kinds, downloads and the uses that pick them here; then the commands that follow (the command when none is named)."`
	List     ModelsListCmd       `cmd:"" help:"The required model (what the commands run when none is named: here or not, what it takes to download and compile) and the optional ones: every chat and embedding model of the definitions, what each is for and whether it is downloaded."`
	Prepare  ModelsPrepareCmd    `cmd:"" aliases:"compile" help:"Make the models named ready, the required one when none is: take them from the sources, then load each once on this machine's NPU, which compiles its programs; they run without the network after."`
	Download ModelsDownloadCmd   `cmd:"" help:"Take the models named from the sources, the required one when none is, without loading them (no NPU needed); their first run compiles them."`
	Outdated konghelper.Outdated `cmd:"" help:"Which conversions of the cache this BonsaiAI would not take as they are (an earlier version, lowering or commit of what they are made from), of every command's models, and whether the sources hold the current ones. Changes nothing."`
	Update   konghelper.Update   `cmd:"" help:"Make the outdated conversions current (only those of the models named, when some are): remove them and prepare their models again (from the sources; on a builder, converted where the sources lack them). One the sources do not hold is kept on a machine that is no builder."`
}

// ModelsPrepareCmd is models prepare [MODEL...]: konghelper's, the required model when none is named.
type ModelsPrepareCmd struct{ konghelper.PrepareByName }

func (c ModelsPrepareCmd) Run(ctx context.Context, app *ai.App) error {
	return c.RunFor(ctx, app, required...)
}

// ModelsDownloadCmd is models download [MODEL...]: konghelper's, the required model when none is named.
type ModelsDownloadCmd struct{ konghelper.DownloadByName }

func (c ModelsDownloadCmd) Run(ctx context.Context, app *ai.App) error {
	return c.RunFor(ctx, app, required...)
}

// ModelsBriefCmd is "bonsaiai-chat models": a line a chat and embedding model, the required one
// first (konghelper.ListBrief), then the commands that follow.
type ModelsBriefCmd struct {
	Models string `placeholder:"FILES" help:"${models_usage}."`
}

// Run lists the models.
func (c *ModelsBriefCmd) Run(app *ai.App) error {
	cat, err := store(c.Models).Catalog() // the definitions, as the commands read them
	if err != nil {
		return err
	}
	konghelper.ListBrief(os.Stdout, app, cat, required, "chat", "embedding", "decision")
	return nil
}

// ModelsListCmd is "bonsaiai-chat models list": the required model as its plan shows it
// (konghelper.ListRequired), then the chat and embedding models of the definitions
// (models.yaml), whether they are downloaded (on AMD's NPU: the export each runs from), and what
// the features mean, as bonsaiaid has them (chatcmd.List).
type ModelsListCmd struct {
	Models string `placeholder:"FILES" help:"${models_usage}."`
}

// Run lists the models.
func (c *ModelsListCmd) Run(ctx context.Context, app *ai.App) error {
	st := store(c.Models)
	if _, err := st.Catalog(); err != nil { // the definitions, as the commands read them
		return err
	}
	if err := konghelper.ListRequired(ctx, app, os.Stdout, required...); err != nil {
		return err
	}
	if err := chatcmd.List(ctx, st, os.Stdout, chatcmd.ListRequest{Full: true, Backend: strings.TrimSpace(os.Getenv(backendEnv))}); err != nil {
		return err
	}
	konghelper.Next(os.Stdout, app, false, required...)
	return nil
}
