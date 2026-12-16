// Package konghelper has the commands of the cli package as kong's structs, to put in the
// command line of an app that parses it with kong (github.com/alecthomas/kong):
//
//	var app = ai.NewApp("interpreter")
//
//	var cmds struct {
//		Run    RunCmd            `cmd:"" default:"withargs" help:"Interpret a recording."`
//		Models konghelper.Models `cmd:"" help:"The models interpreter uses: list, download, prepare."`
//		Status konghelper.Status `cmd:"" help:"This machine's NPU and what uses it."`
//	}
//
//	func main() {
//		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
//		defer stop()
//		k := kong.Parse(&cmds, konghelper.Bind(ctx, app))
//		k.FatalIfErrorf(k.Run())
//	}
//
// Bind gives the commands the app and a context; the app's own commands may take them too
// (func (c *RunCmd) Run(ctx context.Context, app *ai.App) error), and open the app's Runtime
// with Open, which runs them only when "APP models prepare" has made every model ready and
// compiled for this machine's NPU: a command never waits for a download or a compile, which
// its user could not tell from the app being slow.
package konghelper

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/alecthomas/kong"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/cli"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/cachecmd"
	"github.com/shibukawa/bonsaiai/internal/console"
)

// Bind is the kong option that gives the commands of this package, and the app's own, the
// context they run under and the app whose models they look after.
func Bind(ctx context.Context, app *ai.App) kong.Option {
	return kong.OptionFunc(func(k *kong.Kong) error {
		if err := kong.BindTo(ctx, (*context.Context)(nil)).Apply(k); err != nil {
			return err
		}
		return kong.Bind(app).Apply(k)
	})
}

// HelpWithoutArgs is the kong option that shows the app's help, every command, when it is run
// without arguments. An app whose main command is its default (`default:"withargs"`) would else
// show that command's help alone, without the others (models, status). kong.Parse reads the
// arguments after its options are applied, so this goes in its options.
func HelpWithoutArgs() kong.Option {
	return kong.OptionFunc(func(*kong.Kong) error {
		if len(os.Args) == 1 {
			os.Args = append(os.Args, "--help")
		}
		return nil
	})
}

// Models is the command of an app's models: models (the list), models download, models prepare,
// models env.
type Models struct {
	List     ModelsList     `cmd:"" default:"1" help:"The models the app uses and its network: which are here, what the others take to download, what they take running beside what this machine has for models, their licenses (the command when none is named)."`
	Download ModelsDownload `cmd:"" help:"Download the models that are not here and convert their programs, without loading them: no NPU is needed, and the app then starts without the network."`
	Prepare  ModelsPrepare  `cmd:"" aliases:"compile" help:"Download and convert as download does, then load each model once on this machine's NPU, which compiles its programs for it, so that the app's first run does not wait for that."`
	Env      ModelsEnv      `cmd:"" help:"The settings the models are prepared and run with, as go env shows Go's: bonsaiaid's, from the .env files it reads, and the names of what the shell sets that it does not use."`
}

// ModelsEnv is models env (cli.Env).
type ModelsEnv struct {
	JSON bool `help:"Write the settings as JSON."`
}

func (c ModelsEnv) Run(ctx context.Context, app *ai.App) error {
	return cli.Env(ctx, app, cli.EnvOptions{JSON: c.JSON})
}

// ModelsList is models list (cli.List).
type ModelsList struct {
	JSON bool `help:"Write the plan as JSON."`
}

func (c ModelsList) Run(ctx context.Context, app *ai.App) error {
	return cli.List(ctx, app, cli.ListOptions{JSON: c.JSON})
}

// prepareFlags are what download and prepare share.
type prepareFlags struct {
	AcceptLicense bool `name:"accept-license" help:"Accept the licenses that ask to be accepted before their models are downloaded (they are shown; without this, a terminal is asked)."`
	Yes           bool `short:"y" help:"Go on without asking: the sizes to download and on the disk are shown first, and a terminal is asked whether to go on."`
	Quiet         bool `short:"q" help:"Only the stages, not the lines of the downloads and conversions."`
	// Models are models of the definitions to prepare in place of the app's uses.
	Models []string `arg:"" optional:"" name:"model" help:"Models of the definitions to make ready in place of the app's own (each for every use of it this program has)."`
}

func (f prepareFlags) options() cli.PrepareOptions {
	return cli.PrepareOptions{AcceptLicenses: f.AcceptLicense, Yes: f.Yes, Quiet: f.Quiet, Models: f.Models}
}

// ModelsDownload is models download (cli.Download).
type ModelsDownload struct{ prepareFlags }

func (c ModelsDownload) Run(ctx context.Context, app *ai.App) error {
	return cli.Download(ctx, app, c.options())
}

// ModelsPrepare is models prepare (cli.Prepare).
type ModelsPrepare struct{ prepareFlags }

func (c ModelsPrepare) Run(ctx context.Context, app *ai.App) error {
	return cli.Prepare(ctx, app, c.options())
}

// Ready fails unless every model of the app is prepared and compiled for this machine's NPU
// (by this program): the error names those that are not and says to run "APP models prepare".
// An app's command calls it (or Open) before it starts, so that it does not stop half way.
func Ready(ctx context.Context, app *ai.App) error {
	p, err := app.Plan(ctx)
	if err != nil {
		return err
	}
	if p.Compiled() {
		return nil
	}
	var not []string
	for _, it := range p.Items {
		switch {
		case !it.Ready:
			not = append(not, fmt.Sprintf("%s (%s) is not downloaded and converted", it.Use, it.Model))
		case !it.Compiled:
			not = append(not, fmt.Sprintf("%s (%s) is not compiled for this machine's NPU", it.Use, it.Model))
		}
	}
	return fmt.Errorf("%w: %s; \"%s models prepare\" makes them ready (\"%s models\" shows them)", ai.ErrNotPrepared, strings.Join(not, ", "), app.Name, app.Name)
}

// Open is App.Open after Ready.
func Open(ctx context.Context, app *ai.App, opts ...ai.Option) (*ai.Runtime, error) {
	if err := Ready(ctx, app); err != nil {
		return nil, err
	}
	return app.Open(ctx, opts...)
}

// Status is the command of the NPU's status (cli.Status), as bonsaiai status.
type Status struct {
	JSON  bool          `help:"Write all that was read as JSON."`
	Watch time.Duration `short:"w" help:"Show it again every this long (2s) until Ctrl-C: on a terminal, as top does." placeholder:"EVERY"`
	Wake  bool          `help:"Open the NPU and ask it too (its driver's and firmware's details): on Linux this wakes a sleeping NPU for a few seconds."`
}

func (c Status) Run(ctx context.Context, app *ai.App) error {
	return cli.Status(ctx, app, cli.StatusOptions{JSON: c.JSON, Watch: c.Watch, Wake: c.Wake})
}

// PrepareByName and DownloadByName are the commands of the models a program names on its
// command line rather than in its app (bonsaiai, bonsaiai-chat, bonsaiai-image, bonsaiai-audio): models
// prepare [MODEL...] and models download [MODEL...], which make those models of the definitions
// ready as an app's models prepare does (ai.ModelsApp): taken from the sources, and on a builder
// (a source written back to) converted where they lack them. A prepared model runs without the
// network. Bind gives them an app for its name and store (ai.NewApp(PROGRAM)).
//
// A program whose commands run a model when none is named (bonsaiai-chat's LFM3-1.7B, bonsaiai-image's
// image) calls RunFor with those from its own command's Run, so that a bare "models prepare"
// makes them ready; ListRequired shows them for its "models".

// byNameFlags are PrepareByName's and DownloadByName's.
type byNameFlags struct {
	AcceptLicense bool     `name:"accept-license" help:"Accept the licenses that ask to be accepted before their models are downloaded (they are shown; without this, a terminal is asked)."`
	Yes           bool     `short:"y" help:"Go on without asking: the sizes to download and on the disk are shown first, and a terminal is asked whether to go on."`
	Quiet         bool     `short:"q" help:"Only the stages, not the lines of the downloads."`
	Models        []string `arg:"" optional:"" name:"model" help:"Models of the definitions (their names, OWNER/NAME, FAMILY:TAG, a family or a use: the model it picks for this machine's memory, or FAMILY:16g for a machine of 16 GB); the program's required models when none is named."`
}

// Options are the flags as cli's options, with the models named, else required; an error when
// neither names one.
func (f byNameFlags) Options(app *ai.App, required ...string) (cli.PrepareOptions, error) {
	models := f.Models
	if len(models) == 0 {
		models = required
	}
	if len(models) == 0 {
		return cli.PrepareOptions{}, fmt.Errorf("name the models to make ready (\"%s models\" shows them)", app.Name)
	}
	return cli.PrepareOptions{AcceptLicenses: f.AcceptLicense, Yes: f.Yes, Quiet: f.Quiet, Models: models}, nil
}

// PrepareByName is models prepare [MODEL...] (cli.Prepare of ai.ModelsApp).
type PrepareByName struct{ byNameFlags }

func (c PrepareByName) Run(ctx context.Context, app *ai.App) error { return c.RunFor(ctx, app) }

// RunFor is Run with required made ready when no model is named.
func (c PrepareByName) RunFor(ctx context.Context, app *ai.App, required ...string) error {
	o, err := c.Options(app, required...)
	if err != nil {
		return err
	}
	return cli.Prepare(ctx, app, o)
}

// DownloadByName is models download [MODEL...] (cli.Download of ai.ModelsApp).
type DownloadByName struct{ byNameFlags }

func (c DownloadByName) Run(ctx context.Context, app *ai.App) error { return c.RunFor(ctx, app) }

// RunFor is Run with required downloaded when no model is named.
func (c DownloadByName) RunFor(ctx context.Context, app *ai.App, required ...string) error {
	o, err := c.Options(app, required...)
	if err != nil {
		return err
	}
	return cli.Download(ctx, app, o)
}

// ListRequired writes the head of a program's "models list": its required models (the models or
// uses its commands run when none is named) as cli.List plans them, which are here, what the
// others take to download and to compile, then the heading of the optional ones, for the
// program's list of every model it runs to follow (then Next).
func ListRequired(ctx context.Context, app *ai.App, w io.Writer, required ...string) error {
	if len(required) > 0 {
		fmt.Fprintf(w, "Required: what %s runs when no model is named\n\n", app.Name)
		if err := cli.List(ctx, app, cli.ListOptions{Models: required, Out: w, NoNext: true}); err != nil {
			return err
		}
		fmt.Fprintln(w)
	}
	fmt.Fprintf(w, "Optional: the models %s runs by name, use or family (--model NAME)\n\n", app.Name)
	return nil
}

// Next writes the commands that follow a program's "models" (list: its "models list" too, after
// "models", which is a summary): models list, models download [model-name], models prepare
// [model-name]. A program without required models takes <model-name>.
func Next(w io.Writer, app *ai.App, list bool, required ...string) {
	cli.WriteNext(w, app.Name+" models", cli.NextOptions{List: list, Named: true, Required: len(required) == 0})
}

// ListBrief writes a program's "models": a line a model of kinds (all for none) in cat, its name,
// its tag (FAMILY:TAG, "(default)" for the model its family picks here without one), its kind, what preparing it downloads and the uses that pick it on this
// machine, the required models (names or uses) first,
// then the others as optional, then the commands that follow (Next). It downloads nothing.
func ListBrief(w io.Writer, app *ai.App, cat *ai.Catalog, required []string, kinds ...string) {
	picked := map[string][]string{} // a model's uses that pick it here
	for _, u := range cat.Uses {
		if u.Model != "" {
			picked[u.Model] = append(picked[u.Model], u.Name)
		}
	}
	models := cat.OfKind(kinds...)
	var req []ai.ModelInfo
	for _, r := range required {
		name := r
		if _, ok := cat.Model(r); !ok {
			for _, u := range cat.Uses {
				if strings.EqualFold(u.Name, r) || slices.ContainsFunc(u.Aliases, func(a string) bool { return strings.EqualFold(a, r) }) {
					name = u.Model
				}
			}
		}
		if i := slices.IndexFunc(models, func(m ai.ModelInfo) bool { return strings.EqualFold(m.Name, name) }); i >= 0 {
			req = append(req, models[i])
			models = slices.Delete(models, i, i+1)
		}
	}
	// the columns as wide as the longest of both groups (a tabwriter aligns a group at a time)
	tag := func(m ai.ModelInfo) string {
		if m.Family == "" || m.Tag == "" {
			return "-"
		}
		if m.FamilyDefault {
			return m.Family + ":" + m.Tag + " (default)"
		}
		return m.Family + ":" + m.Tag
	}
	size := func(m ai.ModelInfo) string {
		if m.DownloadBytes <= 0 {
			return "-"
		}
		return cache.FormatSize(m.DownloadBytes)
	}
	var nameW, tagW, kindW, sizeW int
	for _, m := range slices.Concat(req, models) {
		nameW, tagW, kindW, sizeW = max(nameW, len(m.Name)), max(tagW, len(tag(m))), max(kindW, len(m.Kind)), max(sizeW, len(size(m)))
	}
	line := func(m ai.ModelInfo) {
		uses := ""
		if u := picked[m.Name]; len(u) > 0 {
			uses = "picked by " + strings.Join(u, ", ")
		}
		fmt.Fprintln(w, strings.TrimRight(fmt.Sprintf("  %-*s  %-*s  %-*s  %*s  %s", nameW, m.Name, tagW, tag(m), kindW, m.Kind, sizeW, size(m), uses), " "))
	}
	if len(req) > 0 {
		fmt.Fprintf(w, "Required (what %s runs when no model is named):\n", app.Name)
		for _, m := range req {
			line(m)
		}
		fmt.Fprintln(w, "Optional (--model NAME, a use or a family):")
	}
	for _, m := range models {
		line(m)
	}
	Next(w, app, true, required...)
}

// Outdated is models outdated (cachecmd.OutdatedCmd, as bonsaiai models outdated): which
// conversions of the cache this bonsaiai would not take as they are (an earlier version, lowering
// or commit of what they are made from), whichever command's models they are, and whether the
// sources hold the current ones. It changes nothing; Update makes them current.
type Outdated struct {
	All     bool `help:"List the conversions that are current too."`
	JSON    bool `help:"Write what was found as JSON."`
	Offline bool `help:"Do not ask the sources whether they hold the current conversions."`
}

func (c Outdated) Run(ctx context.Context, app *ai.App) error {
	return cachecmd.OutdatedCmd{All: c.All, JSON: c.JSON, Offline: c.Offline, Program: app.Name}.Run(ctx)
}

// Update is models update [MODEL...] (RunUpdate), as bonsaiai models update.
type Update struct {
	Models        []string `arg:"" optional:"" name:"model" help:"Only these models' conversions (their names in the definitions); every outdated one when none is named."`
	DryRun        bool     `short:"n" help:"Show what would be removed and prepared again, and do nothing."`
	Yes           bool     `short:"y" help:"Go on without asking."`
	AcceptLicense bool     `name:"accept-license" help:"Accept the licenses that ask to be accepted (they are shown; without this, a terminal is asked)."`
	Quiet         bool     `short:"q" help:"Only the stages, not the lines of the downloads."`
}

func (c Update) Run(ctx context.Context, app *ai.App) error {
	return RunUpdate(ctx, app, UpdateOptions{Models: c.Models, DryRun: c.DryRun, Yes: c.Yes, AcceptLicenses: c.AcceptLicense, Quiet: c.Quiet})
}

// UpdateOptions are how RunUpdate runs: Update's flags, for a program whose own flags give some
// of them (bonsaiai-image's --yes and --accept-license).
type UpdateOptions struct {
	Models         []string // only these models' conversions; every outdated one when empty
	DryRun         bool     // show what would be done, and do nothing
	Yes            bool     // go on without asking
	AcceptLicenses bool
	Quiet          bool
}

// RunUpdate makes the outdated conversions of the cache current (cachecmd.CheckOutdated): it
// lets go of those the sources hold the current one of (cachecmd.Refetched: fetched over the
// outdated one, the files that did not change taken from it), removes the others, and prepares
// their models again (cli.Prepare of ai.ModelsApp: from the sources, and on a builder converted
// where they lack them). A conversion the sources do not hold yet is kept on a machine that is
// no builder, which could not prepare its model else.
func RunUpdate(ctx context.Context, app *ai.App, o UpdateOptions) error {
	out, err := cachecmd.CheckOutdated(ctx, true)
	if err != nil {
		return err
	}
	var take []cache.ExportState
	var models []string
	for _, s := range out.Exports {
		if s.State != cache.ExportOutdated || len(o.Models) > 0 && !slices.ContainsFunc(o.Models, func(m string) bool { return strings.EqualFold(m, s.Model) }) {
			continue
		}
		if !out.Builder && !s.InSources {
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
	cachecmd.WriteOutdated(cachecmd.Outdated{Builder: out.Builder, Exports: take}, false, app.Name)
	these := "these models are"
	if len(models) == 1 {
		these = "this model is"
	}
	fmt.Printf("\nThese are replaced (the files that did not change stay, where the sources hold the current one), and %s prepared again: %s\n", these, strings.Join(models, " "))
	if o.DryRun {
		fmt.Println("(--dry-run: nothing done)")
		return nil
	}
	if !o.Yes {
		if !console.Terminal(os.Stdin) {
			return errors.New("-y updates them (standard input is not a terminal to ask on)")
		}
		fmt.Print("update them? [y/N] ")
		line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
		if a := strings.ToLower(strings.TrimSpace(line)); a != "y" && a != "yes" {
			return errors.New("nothing was updated")
		}
	}
	// one whose current conversion the sources hold stays, let go of (its mark removed): the
	// current one is fetched over it, and what the two have in common is not downloaded again.
	// The others are removed
	var over, gone []string
	for _, s := range take {
		if cachecmd.Refetched(s) {
			over = append(over, s.Path)
		} else {
			gone = append(gone, s.Path)
		}
	}
	replaced := cache.CoreAIHashes(over)
	if len(gone) > 0 {
		if err := cachecmd.RemoveExports(ctx, gone); err != nil {
			return err
		}
	}
	if len(over) > 0 {
		if err := cachecmd.LetGoExports(ctx, over); err != nil {
			return err
		}
	}
	err = cli.Prepare(ctx, app, cli.PrepareOptions{Models: models, Yes: true, AcceptLicenses: o.AcceptLicenses, Quiet: o.Quiet})
	// Core AI's compiled programs of the programs replaced (those kept stay compiled); after a
	// prepare that failed too: of what is still here nothing goes
	if derr := cachecmd.DropCoreAI(ctx, replaced); derr != nil && err == nil {
		fmt.Fprintf(os.Stderr, "Core AI's compiled programs of the conversions replaced were not removed: %v\n", derr)
	}
	return err
}
