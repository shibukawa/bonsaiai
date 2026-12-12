package main

import (
	"context"
	"errors"
	"os"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chatcli"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/server/openai"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// serverFlags are the models a server runs and how they answer (serve, opencode).
type serverFlags struct {
	Model string `short:"m" default:"agent" placeholder:"NAME,..." help:"The models to serve, comma separated: names of bonsaiai-agent models, uses or families (agent, the default: the coding model models.yaml recommends for the machine; translate, plamo3translate:2b), Hugging Face repositories OWNER/NAME, or an export's directory (AMD: one chat model). A request goes to the model it names."`
	Dump  string `type:"path" placeholder:"DIR" help:"Write each chat request, its prompt and the generated text to this directory."`
	chatcli.LoadFlags
	chatcli.ConvertFlags
	chatcli.SamplingFlags
	chatcli.EncoderFlags
	chatcli.EmbedFlags
}

// server loads the models of --model into the OpenAI API's server (ai/server/openai), on the
// Runtime returned, which the caller closes (opencode; bonsaiai-server serves the API on its own).
func (f *serverFlags) server(ctx context.Context) (*openai.Server, *ai.Runtime, error) {
	st, cat, err := f.LoadFlags.Prepare(ctx)
	if err != nil {
		return nil, nil, err
	}
	var (
		chats  []ai.Use[*text.Chatter]
		embeds []ai.Use[*text.Embedder]
		defs   []ai.Definition
		kept   []chatcli.ChatModel
	)
	for _, name := range chatcli.Split(f.Model) {
		name = strings.TrimSpace(name)
		if !chatcli.IsPath(name) {
			if m, err := cat.Find(name, text.Embed(name)); err == nil && m.Kind == string(catalog.KindEmbed) {
				if len(embeds) > 0 && f.EmbedPackage != "" {
					return nil, nil, errors.New("--embed-package is for one embedding model; --model names several")
				}
				u, d, err := chatcli.EmbedUse(st, cat, name, &f.EmbedFlags)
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
		cm, err := chatcli.ChatModelOf(st, cat, name, &f.ConvertFlags, &f.EncoderFlags)
		if err != nil {
			return nil, nil, err
		}
		chats, defs, kept = append(chats, cm.Chat), append(defs, cm.Defs...), append(kept, cm)
	}
	st.Definitions = defs
	app := ai.NewApp(chatcli.Name)
	for _, u := range chats {
		app.Use(u)
	}
	for _, u := range embeds {
		app.Use(u)
	}
	app.Store = st
	rt, err := chatcli.Open(ctx, app, chatcli.Options(&f.LoadFlags, &f.ConvertFlags, "serve")...)
	if err != nil {
		return nil, nil, err
	}
	s, err := openai.Load(ctx, rt, chats, embeds)
	if err != nil {
		rt.Close()
		return nil, nil, err
	}
	chatcli.Prepared(rt)
	for _, cm := range kept {
		cm.Keep(ctx)
	}
	s.Think, s.ThinkBudget, s.Log, s.Dump = f.Think, f.Budget(), chatcli.Logw(), f.Dump
	if f.Given() { // else each model's own (text.Chatter.Sampling)
		sm := f.Sampling()
		s.Sampling = &sm
	}
	return s, rt, nil
}

// OpenCodeCmd is "bonsaiai-agent opencode": the server on a free port from 30000 (or --listen), an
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
