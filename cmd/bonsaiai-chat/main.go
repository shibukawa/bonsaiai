// bonsaiai-chat runs language models on an NPU: chat models (LFM3-1.7B) to talk with or to work as a
// coding agent, and embedding models (PLaMo-Embedding-1B) to turn texts into vectors for search.
//
//	bonsaiai-chat                                        # talk in the terminal
//	bonsaiai-chat "Say hello in one word"                # one answer on standard output, then exit
//	bonsaiai-chat -m translate "こんにちは"                 # PLaMo 3 Translate, size picked by memory
//	bonsaiai-chat -m LFM3-VL-2B --image photo.jpg "What is in it?"
//	bonsaiai-chat agent "fix the bug in the add function of main.go"
//	bonsaiai-chat agent -C ~/src/demo --yes "add a mul function"
//	bonsaiai-chat acp -m LFM3-1.7B                       # the agent for an editor (Agent Client Protocol)
//	bonsaiai-chat search -m plamo-embedding-1b           # search the texts typed by their embeddings
//	bonsaiai-chat opencode [-- opencode arguments]       # OpenCode on the server
//	bonsaiai-chat systemone request.json                 # d1-2B's decisions on a state (SystemOneCmd)
//	bonsaiai-chat models
//
// chat (the command when none is named) and agent take a prompt or a task on the command line,
// answer it and exit; without one they take them in the terminal. What the user asked for (the
// answer, the server's address) is printed as it is; what goes on (downloads, conversions,
// loading) is logged in gray, with "all on the NPU" in green and "NOT all on the NPU" in red for
// each program loaded.
//
// In the terminal a line that starts with / is a command, named as the other chat programs
// name theirs (/help lists them: /exit or /quit, /reset or /clear, and in chat /model, /retry,
// /system, /think, /status). /model lists the chat models to choose one from, each with what
// it takes running and, when it is not here, what it downloads and keeps on the disk; /model
// NAME loads one, asking before a download, and the conversation goes on with it. A model that
// is not here says those sizes before any command downloads it.
//
// --model (-m) takes a name, a family or a use of models.yaml (LFM3-1.7B, chat, translate,
// plamo3translate:2b; a family alone picks for the machine's memory), a Hugging Face repository
// OWNER/NAME, or an export's directory (a value with a / or a leading . or ~: on AMD's NPU, one of
// tools/amd/iron_export_lm.py). models shows the models: the required one (LFM3-1.7B, what chat
// and agent run when none is named; models prepare makes it ready) and the optional ones.
//
// A model's files are kept in bonsaiai/original/OWNER/NAME in the user cache directory
// (BONSAIAI_CACHE moves it; docs/cache-sharing-design.md 7), its programs in bonsaiai/models/NAME. On Apple's Neural
// Engine and Intel's NPU the first run downloads it from Hugging Face and converts it; later runs
// load what is there. A chat model is converted twice with a KV cache of --context tokens,
// --draft (8) tokens per call to generate (a token and the guesses after it, checked at once) and
// 64 to read prompts about 20 times faster; the two share one cache, and a conversation reads
// only what is new since the last answer. LFM3 is split at its full attention layers (--paged):
// bonsaiai-chat attends over the cache in chunks of 8192 itself, so that a step costs in proportion
// to the conversation and the cache's memory grows with it, and the context is the model's
// longest, 262144 tokens. A model that is not split, or --paged -1, costs in proportion to
// --context (16320) whatever the conversation holds; with --tier (4096) its pair is converted for
// the shorter cache too, and a conversation runs on the shortest cache that holds it, moving up
// as it grows. An embedding model is converted once per length in --embed-seq, and a text runs on
// the shortest that holds it. On AMD's NPU a name runs ~/models/NAME.amd-npu2-q4 (else
// NAME.amd-npu2), exports of tools/amd/iron_export_lm.py (docs/amd-npu-models.md).
//
// --package (or --embed-package) takes programs converted by bonsaiai-dev convert instead, separated by
// commas: for a chat model with the same -cache and different -seq, for an embedding model with
// different -seq.
//
// LFM3-VL-2B, LFM3-Audio-2B and LFM3-Omni-2B read images and audio: their first run also converts
// the encoders of the checkpoint, the vision encoder for images of 512x512 and the audio encoder
// for clips of up to 30 seconds. --image and --audio send them with a prompt; in the terminal
// /image FILE and /audio FILE.wav do; image_url and input_audio parts of the API's user messages
// are read. With --package, --vision takes vision encoders converted by bonsaiai-dev convert -arch
// lfm3-vision (a package per image size) and --audio-encoder audio encoders (-arch
// lfm3-audio-encoder, a package per clip length). Speech output is not supported (see bonsaiai-audio tts).
//
// agent is a coding agent: a chat model with four tools, read, edit, write and bash, in the loop
// of Pi (pi.dev) written in Go on the same engine (see AgentCmd). opencode serves on a free port
// from 30000 (or --listen), writes an OpenCode config for the server's chat models, and runs
// OpenCode on this terminal with the arguments after --; when it exits, so does the server. acp
// is the agent for an editor that starts it (Zed's agent_servers), with the Agent Client Protocol
// on standard input and output (see AcpCmd).
//
// Every command runs its models in bonsaiaid (cmd/bonsaiaid) through the ai package: bonsaiaid makes the
// model ready, as the flags define it, and runs it, this process sends the conversation and
// writes the answers; the list, why a use picks a model and the memory kept for one are bonsaiaid's
// too (internal/chatcmd). Two programs using the same model share one copy of it there; it is
// unloaded when the last lets it go. Where the models are and come from (BONSAIAI_CACHE,
// BONSAIAI_MODEL_SOURCE, ...) are bonsaiaid's, read from ~/.config/bonsaiai/.env: a shell of other values
// is told so; BONSAIAI_MODEL_ALLOWLIST goes with the request and narrows bonsaiaid's policy.
// bonsaiai-chat links no engine: with BONSAIAI_DAEMON=off (or auto without bonsaiaid) it says so.
package main

import (
	"context"
	"os"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/console"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

type cli struct {
	Chat      ChatCmd      `cmd:"" default:"withargs" help:"Talk with a chat model, or answer the prompt given and exit (the command when none is named)."`
	Agent     AgentCmd     `cmd:"" help:"A coding agent with read, edit, write and bash: run the task given, or take tasks in the terminal."`
	ACP       AcpCmd       `cmd:"" name:"acp" help:"The coding agent for an editor (Zed, ...): the Agent Client Protocol on standard input and output."`
	Search    SearchCmd    `cmd:"" help:"Search the texts typed by their embeddings (an embedding model)."`
	OpenCode  OpenCodeCmd  `cmd:"" name:"opencode" help:"Serve the chat models and run OpenCode on them in this terminal."`
	SystemOne SystemOneCmd `cmd:"" name:"systemone" help:"Answer typed questions about a state with a d1 decision model: the System One API of llama.cpp's server (Apple's Neural Engine, AMD's NPU)."`

	YesDownload bool      `name:"yes-download" help:"Download a model that is not here without being asked: what it takes to download and on the disk is shown first, and a terminal is asked whether to go on (not agent's -y, which runs its commands without asking)."`
	Models      ModelsCmd `cmd:"" help:"The models: the required one and the optional ones (models), made ready ahead of their runs: prepare [MODEL...] takes them from the sources and compiles them for this machine's NPU (download [MODEL...]: without compiling), the required one when none is named; a run needs no network after, and a model not prepared is an error."`
}

// yes is --yes-download: a model that is not here is downloaded without asking.
var yes bool

func main() {
	ctx, stop := console.Interrupt() // Ctrl-C ends the command, and the process when the command does not return
	defer stop()
	var c cli
	k := kong.Parse(&c,
		kong.Name("bonsaiai-chat"),
		kong.Description("Language models on an NPU: chat, a coding agent (in the terminal or an editor) and search by embeddings; bonsaiai-server serves the OpenAI compatible API."),
		kong.UsageOnError(),
		kong.Vars{
			"models_usage": catalog.ModelsUsage,
			"embed_seqs":   ints(defaultEmbedSeqs),
			"mtp":          mtpAuto,
		},
		kong.BindTo(ctx, (*context.Context)(nil)),
		kong.Bind(ai.NewApp("bonsaiai-chat")),
		kong.Bind(stop))
	yes = c.YesDownload
	console.MeasureEnergy(console.Log(os.Stderr)) // BONSAIAI_ENERGY: the idle power, then each phase's energy in the last lines
	console.RecordRun()                           // for bonsaiai issue: the arguments, the log and how it ended
	err := console.EndInterrupted(k.Run())
	if err == nil {
		console.Done(console.Log(os.Stderr)) // the times, when the command said console.Running; BONSAIAI_PROFILE's profile
	}
	shared.Wait(console.Log(os.Stderr)) // what was made here goes in the sources written back to (after the times)
	k.FatalIfErrorf(err)
}
