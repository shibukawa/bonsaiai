package main

import (
	"context"
	"os"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/cli/konghelper"
	"github.com/shibukawa/bonsaiai/internal/cachecmd"
)

// ModelsCmd is bonsaiai models: every model of the definitions (models list), making models ready
// ahead of their runs (prepare, download: konghelper's), and keeping what the cache holds of
// them current (outdated, update).
type ModelsCmd struct {
	Brief    ModelsBriefCmd            `cmd:"" default:"withargs" hidden:"" help:"A line a model of the definitions (of the kinds named), its kind and the uses that pick it here; then the commands that follow (the command when none is named)."`
	List     ModelsListCmd             `cmd:"" help:"Every model of the definitions in full, of every command (or of the kinds named: chat, embedding, image, depth, music, speech, ...): whether it is downloaded and what each use and family picks for a machine's memory."`
	Prepare  konghelper.PrepareByName  `cmd:"" aliases:"compile" help:"Make the models named ready: take them from the sources, then load each once on this machine's NPU, which compiles its programs; they run without the network after."`
	Download konghelper.DownloadByName `cmd:"" help:"Take the models named from the sources, without loading them (no NPU needed); their first run compiles them."`
	Outdated konghelper.Outdated       `cmd:"" help:"Which conversions of the cache this bonsaiai would not take as they are (an earlier version, lowering or commit of what they are made from), and whether the sources hold the current ones. Changes nothing."`
	Update   konghelper.Update         `cmd:"" help:"Make the outdated conversions current: remove them and prepare their models again (from the sources; on a builder, converted where the sources lack them). One the sources do not hold is kept on a machine that is no builder."`
}

// ModelsBriefCmd is bonsaiai models [KIND...]: a line a model (konghelper.ListBrief).
type ModelsBriefCmd struct {
	Kinds []string `arg:"" optional:"" name:"kind" help:"Only the models of these kinds."`
}

func (c ModelsBriefCmd) Run(app *ai.App) error {
	cat, err := app.Store.Catalog()
	if err != nil {
		return err
	}
	konghelper.ListBrief(os.Stdout, app, cat, nil, c.Kinds...)
	return nil
}

// ModelsListCmd is bonsaiai models list [KIND...] (cachecmd.List).
type ModelsListCmd struct {
	Kinds []string `arg:"" optional:"" name:"kind" help:"Only the models of these kinds."`
}

func (c ModelsListCmd) Run(ctx context.Context, app *ai.App) error {
	if err := cachecmd.List(ctx, os.Stdout, nil, c.Kinds...); err != nil {
		return err
	}
	konghelper.Next(os.Stdout, app, false)
	return nil
}
