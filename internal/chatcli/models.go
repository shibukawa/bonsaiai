package chatcli

import (
	"context"
	"os"
	"strings"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/cli/konghelper"
	"github.com/shibukawa/bonsaiai/internal/chatcmd"
)

// Required are the models bonsaiai-chat and bonsaiai-agent run when none is named: their --model
// (main_test checks they agree), which a bare "models prepare" makes ready.
var Required = []string{"LFM3-1.7B"}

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
	return c.RunFor(ctx, app, Required...)
}

// ModelsDownloadCmd is models download [MODEL...]: konghelper's, the required model when none is named.
type ModelsDownloadCmd struct{ konghelper.DownloadByName }

func (c ModelsDownloadCmd) Run(ctx context.Context, app *ai.App) error {
	return c.RunFor(ctx, app, Required...)
}

// ModelsBriefCmd is "bonsaiai-chat models": a line a chat and embedding model, the required one
// first (konghelper.ListBrief), then the commands that follow.
type ModelsBriefCmd struct {
	Models string `placeholder:"FILES" help:"${models_usage}."`
}

// Run lists the models.
func (c *ModelsBriefCmd) Run(app *ai.App) error {
	cat, err := Store(c.Models).Catalog() // the definitions, as the commands read them
	if err != nil {
		return err
	}
	konghelper.ListBrief(os.Stdout, app, cat, Required, "chat", "embedding", "decision")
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
	st := Store(c.Models)
	if _, err := st.Catalog(); err != nil { // the definitions, as the commands read them
		return err
	}
	if err := konghelper.ListRequired(ctx, app, os.Stdout, Required...); err != nil {
		return err
	}
	if err := chatcmd.List(ctx, st, os.Stdout, chatcmd.ListRequest{Full: true, Backend: strings.TrimSpace(os.Getenv(backendEnv))}); err != nil {
		return err
	}
	konghelper.Next(os.Stdout, app, false, Required...)
	return nil
}
