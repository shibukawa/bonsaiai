---
title: Agents and servers
description: ai/agent — chat models that call tools, a coding agent, MCP, memory, a voice assistant; ai/server — the OpenAI API, ACP and System One for your app.
sidebar:
  order: 7
---

These packages build on [Text](/bonsaiai/library/text/): a chat model that calls tools, and the APIs the commands serve, for an app to serve itself.

## An agent with tools

`ai/agent` runs a conversation in which the model may call tools, round after round, before it answers.

```go
clock := agent.Tool{
	Name:        "now",
	Description: "The current date and time.",
	Run: func(ctx context.Context, args agent.Args) (string, error) {
		return time.Now().Format(time.RFC1123), nil
	},
}
c, _ := chat.Get(ctx, rt) // chat = text.Chat("chat")
a := agent.New(c, agent.Config{System: "You are a helpful assistant.", Tools: []agent.Tool{clock}})
answer, err := a.Turn(ctx, "What day is it?", agent.TurnOptions{Text: func(d string) { fmt.Print(d) }})
```

The conversation is kept short for quick prompts: it is forgotten after a while without a request, and the oldest turns are dropped. The system prompt and the tools stay fixed, so the model's cache holds them (`Prime` reads them ahead). A `Tool` marked `Slow` (it goes to the network) is reported before it runs, so a voice can say a word of waiting.

| Package | What it adds |
|---|---|
| `ai/agent/coding` | A coding agent of four tools (read, edit, write, bash), plus web or Wikipedia search; old tool results are folded to stay in the context. `bonsaiai-chat agent` runs it |
| `ai/agent/mcp` | Tools from Model Context Protocol servers over stdio, for the coding agent |
| `ai/agent/memory` | Notes kept between conversations ("remember that…") in a store of the app's: a file, a database |
| `ai/agent/voice` | A voice assistant called by its name: listen, answer aloud as soon as it can (the [voice-agent](/bonsaiai/samples/voice-agent/) sample) |

## Serving APIs from your app

| Package | Serves | Used by |
|---|---|---|
| `ai/server/openai` | OpenAI's API: models, chat completions (streamed, tools, `response_format`), responses, embeddings, audio, images | `bonsaiai-server` |
| `ai/server/acp` | The Agent Client Protocol, for editors such as Zed to run the coding agent | `bonsaiai-chat acp` |
| `ai/server/systemone` | llama.cpp server's System One API for decision models | `bonsaiai-chat systemone --listen` |
| `ai/server` | What they share: API keys, CORS, `GET /health` | |

Each is an `http.Handler` to serve or mount in a server of your own. Without API keys a server is for the machine itself (`server.Loopback`).

Reference: [pkg.go.dev ai/agent](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/agent), [ai/server](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/server)
