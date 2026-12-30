---
title: bonsaiai-agent
description: A coding agent on a chat model on the NPU — in the terminal, in an editor over ACP, or OpenCode on the models.
sidebar:
  order: 2
---

:::note[Before the first run]
This command runs its models in **bonsaiaid**, a per-user service shared by every Bonsai AI Engine command, which the command starts when it needs it. Install the commands once: Homebrew on a Mac and on Linux, the installer (`.msi`) of the [releases](https://github.com/shibukawa/bonsaiai/releases/latest) on Windows, or Go.

```sh
brew install shibukawa/tap/bonsaiai                       # Mac, Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # or with Go
```

The other ways and the NPU's driver: [Install](/bonsaiai/install/).
:::

A coding agent with four tools (read, edit, write, bash) and a short system prompt, so that a 1.7B model can drive it: about 630 tokens of prompt where OpenCode's first request takes about 7.4K, leaving the context for the task. It runs on the same engine as bonsaiai-chat, with no HTTP in between.

Its model is the use `agent`: from 16 GB on Apple, AMD and Qualcomm, FrogNano-4B (Microsoft's Qwen3.5-4B trained further as a coding agent, English and Python first), which solves 121 of agentbench's 130 Exercism exercises. It writes code at 21.6–25.9 tokens/s on an M2, 21.5–31.8 on a Ryzen AI 9 365 (62 on an edit, with drafts from the prompt) and 22–26 on a Snapdragon X2 Plus. On 8 GB and on Intel it is LFM3-1.7B. `-m` picks another.

## In the terminal

```sh
bonsaiai-agent "fix the bug in the add function of main.go"     # run one task and exit
bonsaiai-agent -C ~/src/demo --allow "go *,ls*" "add a mul function"
bonsaiai-agent                                                  # take tasks in the terminal
```

- It works in `-C` (the current directory) and writes no file outside it; on Linux its commands are confined with Landlock to that directory.
- It asks before each command or change to a file. `--allow` lets matching commands run without asking, `-y` asks nothing.
- A check runs after every round that changes a file (`go test ./...` for a `go.mod`, `cargo test`, `npm test`, pytest, `make test`, or `--check COMMAND`); a task that ends while it fails exits with status 1.
- It keeps notes between conversations, per folder: say "remember that the tests run with make check" and it does (`/memory` shows them, `--no-notes` turns them off).
- `--tools search` makes an assistant that looks facts up (Wikipedia, Brave or SearXNG) instead of recalling them.

## Finding code in a large project

The agent can look code up in a map it builds of the project: the definitions of Go, JavaScript, TypeScript and Python, who calls them, what they call and which tests reach them. How a model uses it is a setting of the model (`code_search` in models.yaml, or `--code-search`):

- `explore`: a tool that shows a name's source, its callers and its tests in one call (gpt-oss-20b)
- `hints`: no new tool; after `ls` and `grep` the agent adds what the map knows (a directory's declarations, where a name is defined)
- `grep`: neither, the default

On a benchmark of our own (a web service of about 7,000 lines in Go, JavaScript and Python, with bugs to fix and features to add), gpt-oss-20b with `explore` read 15–30 % fewer tokens of prompt and solved as many bugs. The smaller models already find the code with `grep`: for them the new tool did not help (Gemma 4 E4B did worse with it), the hints a little.

## In an editor (ACP)

`bonsaiai-agent acp` is the same agent for editors that speak the Agent Client Protocol (Zed and others). In Zed's `settings.json`:

```json
{ "agent_servers": { "bonsaiai": { "command": "bonsaiai-agent", "args": ["acp", "-m", "LFM3-1.7B"] } } }
```

Each session works in the editor's directory and has a mode chosen there: `ask` (the default), `edit` (changes files without asking) or `yes`. Edits show as diffs, files open in the editor are read with their unsaved changes, and the MCP servers the editor passes become tools. Sessions are kept and can be opened again.

## OpenCode

```sh
bonsaiai-agent opencode                     # serve the chat models and run OpenCode on them
bonsaiai-agent opencode -- run "fix the bug in main.go"
```

## Useful flags

| Flag | What it does |
|---|---|
| `-m NAME` | The chat model (one with tool calls): `chat`, a family, a name |
| `-C DIR` | The working directory |
| `-y`, `--allow PATTERNS` | Run without asking; commands allowed without asking |
| `--check COMMAND`, `--no-check` | The command that checks the work |
| `--tools LIST` | `read,edit,write,bash` by default; `search`, `fetch`, `check`, `explore` too |
| `--code-search HOW` | `explore`, `hints` or `grep` (default: the model's own) |
| `--steps N`, `-n N` | Most rounds of a task (30), tokens of an answer (2048) |
| `--yes-download` | Download a model that is not here without asking |

Everything else: [CHAT.md](https://github.com/shibukawa/bonsaiai/blob/main/CHAT.md), sections 6 to 8
