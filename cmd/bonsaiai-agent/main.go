// bonsaiai-agent is the coding agent on a chat model on an NPU: in the terminal, for an editor,
// or OpenCode on the models served.
//
//	bonsaiai-agent "fix the bug in the add function of main.go"
//	bonsaiai-agent -C ~/src/demo --yes "add a mul function"
//	bonsaiai-agent                                        # tasks in the terminal
//	bonsaiai-agent --check "go test ./..." "make the tests pass"
//	bonsaiai-agent acp -m LFM3-1.7B                       # for an editor (Agent Client Protocol)
//	bonsaiai-agent opencode [-- opencode arguments]       # OpenCode on the server
//	bonsaiai-agent models
//
// run (the command when none is named) is a chat model with four tools, read, edit, write and
// bash, in the loop of Pi (pi.dev) written in Go (ai/agent/coding; see AgentCmd): with a task on
// the command line it runs the task and exits, 0 when the model answered and 1 otherwise (a
// check that still fails, an answer cut short, a loop); without one it takes tasks in the
// terminal, where a line that starts with / is a command (/help lists them). acp is the same
// agent for an editor that starts it (Zed's agent_servers), with the Agent Client Protocol on
// standard input and output (see AcpCmd). opencode serves the chat models on a free port from
// 30000 (or --listen), writes an OpenCode config for them, and runs OpenCode on this terminal
// with the arguments after --; when it exits, so does the server.
//
// --model (-m), the models' files and how they run are bonsaiai-chat's (internal/chatcli: the
// flags, models and the commands of a conversation the two share): a name, a family or a use of
// models.yaml, a Hugging Face repository OWNER/NAME, or an export's directory. models shows the
// models and makes them ready ahead of a run. Every command runs its models in bonsaiaid
// (cmd/bonsaiaid) through the ai package, as bonsaiai-chat's do.
package main

import (
	"context"
	"os"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/chatcli"
	"github.com/shibukawa/bonsaiai/internal/console"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// name is the command's, and the app's of its models.
const name = "bonsaiai-agent"

type cli struct {
	Task     AgentCmd    `cmd:"" name:"run" default:"withargs" help:"A coding agent with read, edit, write and bash: run the task given, or take tasks in the terminal (the command when none is named)."`
	ACP      AcpCmd      `cmd:"" name:"acp" help:"The coding agent for an editor (Zed, ...): the Agent Client Protocol on standard input and output."`
	OpenCode OpenCodeCmd `cmd:"" name:"opencode" help:"Serve the chat models and run OpenCode on them in this terminal."`

	YesDownload bool              `name:"yes-download" help:"Download a model that is not here without being asked: what it takes to download and on the disk is shown first, and a terminal is asked whether to go on (not -y, which runs the agent's commands without asking)."`
	Models      chatcli.ModelsCmd `cmd:"" help:"The models: the required one and the optional ones (models), made ready ahead of their runs: prepare [MODEL...] takes them from the sources and compiles them for this machine's NPU (download [MODEL...]: without compiling), the required one when none is named; a run needs no network after, and a model not prepared is an error."`
}

func main() {
	chatcli.Name = name
	ctx, stop := console.Interrupt() // Ctrl-C ends the command, and the process when the command does not return
	defer stop()
	var c cli
	k := kong.Parse(&c,
		kong.Name(name),
		kong.Description("The coding agent on a chat model on an NPU: in the terminal, for an editor (ACP), or OpenCode on the models served; bonsaiai-chat talks with the models."),
		kong.UsageOnError(),
		kong.Vars{
			"models_usage": catalog.ModelsUsage,
			"embed_seqs":   chatcli.Ints(chatcli.DefaultEmbedSeqs),
			"mtp":          chatcli.MTPAuto,
		},
		kong.BindTo(ctx, (*context.Context)(nil)),
		kong.Bind(ai.NewApp(name)),
		kong.Bind(stop),
		kong.Bind(chatcli.AgentRequired))
	chatcli.Yes = c.YesDownload
	console.MeasureEnergy(console.Log(os.Stderr)) // BONSAIAI_ENERGY: the idle power, then each phase's energy in the last lines
	console.RecordRun()                           // for bonsaiai issue: the arguments, the log and how it ended
	err := console.EndInterrupted(k.Run())
	if err == nil {
		console.Done(console.Log(os.Stderr)) // the times, when the command said console.Running; BONSAIAI_PROFILE's profile
	}
	shared.Wait(console.Log(os.Stderr)) // what was made here goes in the sources written back to (after the times)
	k.FatalIfErrorf(err)
}
