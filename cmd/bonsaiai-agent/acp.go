package main

import (
	"context"
	"github.com/alecthomas/kong"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/chatcli"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/agent/coding"
	"github.com/shibukawa/bonsaiai/ai/agent/memory"
	"github.com/shibukawa/bonsaiai/ai/server/acp"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/envfile"
)

// AcpCmd is "bonsaiai-agent acp": the coding agent of AgentCmd for an editor, with the Agent Client
// Protocol (agentclientprotocol.com) on standard input and output (ai/server/acp). The editor
// starts it, as Zed's agent_servers do:
//
//	"agent_servers": {"bonsaiai": {"command": "bonsaiai-agent", "args": ["acp", "-m", "LFM3-1.7B"]}}
//
// Each session works in the directory the editor gives it (its AGENTS.md, its notes), with the
// tools of the MCP servers it passes (stdio; ai/agent/mcp), all on one chat model, loaded while
// the editor starts: the first session waits for it, and a model that is not here is downloaded
// without asking (what it takes is logged). Before a command or a change to a file the editor
// asks, as the session's mode says (ask; edit changes files without asking; yes, which --yes
// makes the default, asks nothing), unless the command matches --allow. The sessions are kept in
// ~/.config/bonsaiai/sessions (--no-keep-sessions: not), so that the editor lists them and opens one
// again; with an editor that reads and writes files, the agent reads its buffers and its changes
// go into them. What goes on is logged on standard error, which the editor keeps; anything else
// printed goes there too, so that standard output holds the protocol alone.
type AcpCmd struct {
	Keep bool `name:"keep-sessions" default:"true" negatable:"" help:"Keep the sessions in the user's settings (~/.config/bonsaiai/sessions), so that the editor lists them and opens one again (session/list, load, resume)."`
	agentFlags
}

// Run loads the model and answers the editor until it closes the pipes.
func (c *AcpCmd) Run(ctx context.Context, kctx *kong.Context) error {
	c.typed = typedFlags(kctx)
	if err := c.check(); err != nil {
		return err
	}
	out := os.Stdout
	os.Stdout = os.Stderr // the protocol's alone

	// the model loads while the editor starts and makes its first session
	lctx, cancel := context.WithCancel(ctx)
	ready := make(chan struct{})
	var (
		e    *text.Chatter
		rt   *ai.Runtime
		lerr error
	)
	go func() {
		defer close(ready)
		e, rt, lerr = c.load(lctx)
	}()
	defer func() {
		cancel()
		<-ready
		if rt != nil {
			rt.Close()
		}
	}()
	model := func(ctx context.Context) (*text.Chatter, error) {
		select {
		case <-ready:
			return e, lerr
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	store := ""
	if d := envfile.UserDir(); c.Keep && d != "" {
		store = filepath.Join(d, "sessions")
	}
	a := &acp.Agent{
		Name: chatcli.Name, Yes: c.Yes, Log: chatcli.Logw(), Store: store,
		Model: func(ctx context.Context) (coding.Model, error) {
			e, err := model(ctx)
			if err != nil {
				return nil, err
			}
			return e, nil
		},
		Config: func(ctx context.Context, cwd string) (coding.Config, error) {
			e, err := model(ctx)
			if err != nil {
				return coding.Config{}, err
			}
			cfg, err := c.config(e, cwd)
			if err != nil {
				return cfg, err
			}
			if c.Notes {
				_, store, err := openNotes(ctx, memory.DefaultDir(), cwd, "")
				if err != nil {
					return cfg, err
				}
				cfg.Memory = store
			}
			return cfg, nil
		},
	}
	console.Notef("bonsaiai-agent acp: the Agent Client Protocol on standard input and output\n")
	err := a.Serve(ctx, os.Stdin, out)
	if ctx.Err() != nil {
		return nil // the editor or Ctrl-C ended it
	}
	return err
}
