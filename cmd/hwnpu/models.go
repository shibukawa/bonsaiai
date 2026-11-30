package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/shibukawa/hwnpu/ai"
	aicli "github.com/shibukawa/hwnpu/ai/cli"
	"github.com/shibukawa/hwnpu/ai/cli/konghelper"
	"github.com/shibukawa/hwnpu/internal/cache"
	"github.com/shibukawa/hwnpu/internal/cachecmd"
	"github.com/shibukawa/hwnpu/internal/console"
)

// ModelsCmd is hwnpu models: every model of the definitions (models list), making models ready
// ahead of their runs (prepare, download: konghelper's), and keeping what the cache holds of
// them current (outdated, update).
type ModelsCmd struct {
	Brief    ModelsBriefCmd            `cmd:"" default:"withargs" hidden:"" help:"A line a model of the definitions (of the kinds named), its kind and the uses that pick it here; then the commands that follow (the command when none is named)."`
	List     ModelsListCmd             `cmd:"" help:"Every model of the definitions in full, of every command (or of the kinds named: chat, embedding, image, depth, music, speech, ...): whether it is downloaded and what each use and family picks for a machine's memory."`
	Prepare  konghelper.PrepareByName  `cmd:"" aliases:"compile" help:"Make the models named ready: take them from the sources, then load each once on this machine's NPU, which compiles its programs; they run without the network after."`
	Download konghelper.DownloadByName `cmd:"" help:"Take the models named from the sources, without loading them (no NPU needed); their first run compiles them."`
	Outdated cachecmd.OutdatedCmd      `cmd:"" help:"Which conversions of the cache this hwnpu would not take as they are (an earlier version, lowering or commit of what they are made from), and whether the sources hold the current ones. Changes nothing."`
	Update   UpdateCmd                 `cmd:"" help:"Make the outdated conversions current: remove them and prepare their models again (from the sources; on a builder, converted where the sources lack them). One the sources do not hold is kept on a machine that is no builder."`
}

// ModelsBriefCmd is hwnpu models [KIND...]: a line a model (konghelper.ListBrief).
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

// ModelsListCmd is hwnpu models list [KIND...] (cachecmd.List).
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

// UpdateCmd is hwnpu models update [MODEL...].
type UpdateCmd struct {
	Models        []string `arg:"" optional:"" name:"model" help:"Only these models' conversions (their names in the definitions); every outdated one when none is named."`
	DryRun        bool     `short:"n" help:"Show what would be removed and prepared again, and do nothing."`
	Yes           bool     `short:"y" help:"Go on without asking."`
	AcceptLicense bool     `name:"accept-license" help:"Accept the licenses that ask to be accepted (they are shown; without this, a terminal is asked)."`
	Quiet         bool     `short:"q" help:"Only the stages, not the lines of the downloads."`
}

func (c UpdateCmd) Run(ctx context.Context, app *ai.App) error {
	o, err := cachecmd.CheckOutdated(ctx, true)
	if err != nil {
		return err
	}
	var take []cache.ExportState
	var models []string
	for _, s := range o.Exports {
		if s.State != cache.ExportOutdated || len(c.Models) > 0 && !slices.ContainsFunc(c.Models, func(m string) bool { return strings.EqualFold(m, s.Model) }) {
			continue
		}
		if !o.Builder && !s.InSources {
			fmt.Fprintf(os.Stderr, "%s: kept %s: the sources do not hold the current one yet (a builder, a source with ?writeback=true, puts it there)\n", s.Model, s.Path)
			continue
		}
		take = append(take, s)
		if !slices.Contains(models, s.Model) {
			models = append(models, s.Model)
		}
	}
	if len(take) == 0 {
		fmt.Println("nothing to update")
		return nil
	}
	cachecmd.WriteOutdated(cachecmd.Outdated{Builder: o.Builder, Exports: take}, false)
	fmt.Printf("\nThese go, and %s prepared again: %s\n", plural(len(models), "this model is", "these models are"), strings.Join(models, " "))
	if c.DryRun {
		fmt.Println("(--dry-run: nothing done)")
		return nil
	}
	if !c.Yes {
		if !console.Terminal(os.Stdin) {
			return errors.New("-y updates them (standard input is not a terminal to ask on)")
		}
		fmt.Print("update them? [y/N] ")
		line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
		if a := strings.ToLower(strings.TrimSpace(line)); a != "y" && a != "yes" {
			return errors.New("nothing was updated")
		}
	}
	paths := make([]string, len(take))
	for i, s := range take {
		paths[i] = s.Path
	}
	if err := cachecmd.RemoveExports(ctx, paths); err != nil {
		return err
	}
	return aicli.Prepare(ctx, app, aicli.PrepareOptions{Models: models, Yes: true, AcceptLicenses: c.AcceptLicense, Quiet: c.Quiet})
}

func plural(n int, one, many string) string {
	if n == 1 {
		return one
	}
	return many
}
