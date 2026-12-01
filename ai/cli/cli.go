// Package cli has the commands that look after an app's models, for the command line of an
// app made with the ai package: what its models are and what they take, downloading them ahead
// of the first run, compiling them for this machine's NPU, and the NPU's status.
//
// It depends on no command line library. An app calls the functions from the commands of
// whatever it parses its command line with:
//
//	cli.List(ctx, app, cli.ListOptions{})        // "myapp models"
//	cli.Download(ctx, app, cli.PrepareOptions{}) // "myapp models download"
//	cli.Prepare(ctx, app, cli.PrepareOptions{})  // "myapp models prepare"
//	cli.Status(ctx, app, cli.StatusOptions{})    // "myapp status"
//
// or hands its arguments over, for an app without one:
//
//	if handled, err := cli.Run(ctx, app, os.Args[1:]); handled {
//		// "models ..." or "status ..." was run
//	}
//
// The package konghelper has the same commands as kong's structs.
package cli

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/flow"
	"github.com/shibukawa/bonsaiai/internal/aiensure"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/npustatus"
)

// ListOptions are how List writes.
type ListOptions struct {
	// JSON writes the plan as JSON instead of the table.
	JSON bool
	// Models are models of the definitions to list in place of the app's uses (ai.ModelsApp),
	// as PrepareOptions.Models are prepared.
	Models []string
	// NoNext leaves out the commands that follow (WriteNext): for a program that writes its own.
	NoNext bool
	// Out is where it is written (nil: the standard output).
	Out io.Writer
}

// planJSON is List's JSON.
type planJSON struct {
	App           string       `json:"app"`
	Target        string       `json:"target"`
	MachineGB     int          `json:"machine_gb"`
	UsableGB      float64      `json:"usable_gb"`
	Fits          bool         `json:"fits"`
	Ready         bool         `json:"ready"`
	Compiled      bool         `json:"compiled"`
	DownloadBytes int64        `json:"download_bytes"`
	MemoryGB      float64      `json:"memory_gb"`
	InTurns       [][]string   `json:"in_turns,omitempty"`
	Items         []ai.Item    `json:"items"`
	Licenses      []ai.License `json:"licenses"`
}

// List writes the models the app uses and its network: which models are here, what the others
// take to download, what each takes running, what they take together beside what the machine
// has for models, and their licenses. It downloads nothing.
func List(ctx context.Context, app *ai.App, o ListOptions) error {
	out := o.Out
	if out == nil {
		out = os.Stdout
	}
	if len(o.Models) > 0 {
		a, err := ai.ModelsApp(app, o.Models...)
		if err != nil {
			return err
		}
		app = a
	}
	p, err := app.Plan(ctx)
	if err != nil {
		return err
	}
	if o.JSON {
		e := json.NewEncoder(out)
		e.SetIndent("", "  ")
		return e.Encode(planJSON{App: app.Name, Target: p.Target(), MachineGB: p.MachineGB(), UsableGB: p.UsableGB(), Fits: p.Fits(), Ready: p.Ready(), Compiled: p.Compiled(),
			DownloadBytes: p.DownloadBytes(), MemoryGB: p.MemoryGB(), InTurns: p.InTurns(), Items: p.Items, Licenses: p.Licenses()})
	}
	WritePlan(out, app, p)
	if !o.NoNext {
		WriteNext(out, app.Name+" models", NextOptions{})
	}
	return nil
}

// NextOptions are what WriteNext writes.
type NextOptions struct {
	// List writes "models list" too: for a program whose "models" is a summary.
	List bool
	// Named writes the commands with [model-name] (Required: <model-name>), for a program whose
	// download and prepare take the models to make ready.
	Named, Required bool
}

// WriteNext writes the commands that follow a list of the models (models is "APP models"), so
// that its user knows what to run next: models list, models download and models prepare.
func WriteNext(w io.Writer, models string, o NextOptions) {
	arg, which := "", "the models"
	switch {
	case o.Required:
		arg, which = " <model-name>", "the models named"
	case o.Named:
		arg, which = " [model-name]", "the required models, or those named"
	}
	tw := tabwriter.NewWriter(w, 0, 0, 3, ' ', 0)
	fmt.Fprintln(tw, "\nNext:")
	if o.List {
		fmt.Fprintf(tw, "  %s list\tevery model in full: what it takes to download and running, what each use picks\n", models)
	}
	fmt.Fprintf(tw, "  %s download%s\tdownload and convert %s (no NPU needed)\n", models, arg, which)
	fmt.Fprintf(tw, "  %s prepare%s\tdownload, then compile for this machine's NPU: runs without the network after\n", models, arg)
	tw.Flush()
}

// state is how the list says where an item stands: not here, its files here but not prepared
// (its parts all here: preparing registers or converts them, downloading nothing), prepared and
// not compiled (its first load compiles it), or ready.
func state(it ai.Item, target string) string {
	switch {
	case !it.Ready && it.Downloaded():
		return "downloaded, not prepared"
	case !it.Ready:
		return "missing"
	case it.Bundle != "":
		return "bundled"
	case it.Compiled:
		return "compiled"
	case target == "":
		return "ready"
	}
	return "prepared, not compiled"
}

// compiles is what the first load of an item compiles, as the list says it: its programs (those
// not compiled here before) and about how long they take when this machine's compiles of before
// tell ("40 programs, ~3h00m"); "-" when it is compiled, runs on no NPU here, its parts are not
// known or all are compiled.
func compiles(it ai.Item, target string) string {
	if it.Compiled || target == "" {
		return "-"
	}
	out := ai.ProgramsToCompile(it.Parts)
	if out == "" {
		return "-"
	}
	if left := it.CompileTime(); left > 0 {
		out += ", ~" + console.Duration(left)
	}
	return out
}

func size(n int64) string {
	if n <= 0 {
		return "-"
	}
	return cache.FormatSize(n)
}

func gb(x float64) string {
	if x <= 0 {
		return "-"
	}
	return fmt.Sprintf("%.1f GB", x)
}

// WritePlan writes a plan as List does: the table of the models, what they come to, and the
// app's network.
func WritePlan(w io.Writer, app *ai.App, p *ai.Plan) {
	target := p.Target()
	if target == "" {
		fmt.Fprintf(w, "%s's models (no NPU that runs them was found here: they can be downloaded, not loaded)\n\n", app.Name)
	} else {
		fmt.Fprintf(w, "%s's models, for this machine's NPU (%s)\n\n", app.Name, target)
	}
	licenses := map[string]ai.License{}
	for _, l := range p.Licenses() {
		licenses[l.Model] = l
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "USE\tROLE\tMODEL\tSTATE\tDOWNLOAD\tCOMPILE\tMEMORY\tLICENSE")
	for _, it := range p.Items {
		l := licenses[it.Model]
		lic := l.ID
		if l.Class != "" && l.Class != "open" {
			lic += " (" + l.Class + ")"
		}
		if l.Accept && !l.Accepted {
			lic += ", to accept"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", it.Use, it.Role, it.Model, state(it, target), size(it.Download), compiles(it, target), gb(it.MemoryGB), lic)
	}
	tw.Flush()
	fmt.Fprintln(w)
	var turns []string
	for _, g := range p.InTurns() {
		turns = append(turns, strings.Join(g, " and "))
	}
	together := "running together"
	if len(turns) > 0 {
		together = "at once (" + strings.Join(turns, "; ") + " in turns)"
	}
	running := fmt.Sprintf("about %s %s; bonsaiai counts on about %.0f GB for models on a machine of %d GB", gb(p.MemoryGB()), together, p.UsableGB(), p.MachineGB())
	switch {
	case p.Compiled():
		fmt.Fprintf(w, "All here and compiled; %s.\n", running)
	case p.Ready():
		fmt.Fprintf(w, "All here, not compiled for the NPU yet (prepare compiles them ahead of the first run); %s.\n", running)
	default:
		down := "Their checkpoints are here or come from the sources"
		if n := p.DownloadBytes(); n > 0 {
			down = "About " + size(n) + " to download"
		}
		fmt.Fprintf(w, "%s; %s.\n", down, running)
	}
	if !p.Fits() {
		fmt.Fprintf(w, "Together they take more than bonsaiai counts on for models here, and the NPU's memory cannot be swapped out: the other applications may be pushed to swap. The app is to pick smaller models for this memory (ai.Use's At and As) or run them one after another (App.InTurns).\n")
	}
	for _, it := range p.Items {
		if strings.Contains(it.Why, "by the app") {
			fmt.Fprintf(w, "%s: %s\n", it.Use, it.Why)
		}
	}
	if lines := network(app.Network()); len(lines) > 0 {
		fmt.Fprintf(w, "\nThe network:\n  %s\n", strings.Join(lines, "\n  "))
	}
}

// network writes a network as its chains, a line each: "mic → vad → transcribe (keep 4) → out".
// A node whose output goes to several nodes ends its line with them, and each goes on in a line
// of its own.
func network(nodes []flow.NodeInfo) []string {
	var lines []string
	line := ""
	for i, n := range nodes {
		if line == "" {
			line = n.Name
		}
		if len(n.To) == 1 && i+1 < len(nodes) && nodes[i+1].Name == n.To[0].To {
			line += " → " + edge(n.To[0])
			continue
		}
		if len(n.To) > 0 {
			var to []string
			for _, e := range n.To {
				to = append(to, edge(e))
			}
			line += " → " + strings.Join(to, ", ")
		}
		if strings.Contains(line, "→") {
			lines = append(lines, line)
		}
		line = ""
	}
	return lines
}

func edge(e flow.EdgeInfo) string {
	if e.Policy == "" {
		return e.To
	}
	return e.To + " (" + e.Policy + ")"
}

// PrepareOptions are how Download and Prepare run.
type PrepareOptions struct {
	// AcceptLicenses accepts the licenses that ask to be accepted before their models are
	// downloaded (they are shown). Without it they are asked for when In is a terminal, and
	// refused otherwise.
	AcceptLicenses bool
	// Yes goes on without asking. Without it, what the models that are not here take to
	// download and on the disk is shown first (ai.Plan.Need), and a terminal is asked whether to
	// go on (Confirm); off a terminal it is only shown.
	Yes bool
	// Confirm, when set, is called in place of the question with the plan when a model is not
	// here, before anything is downloaded: an app's own way of asking (a dialog), with
	// Plan.Need's sizes. Its error ends the run, and nothing is downloaded.
	Confirm func(*ai.Plan) error
	// Quiet leaves out the lines of the downloads and conversions: only the stages are written.
	Quiet bool
	// Models are models of the definitions to prepare in place of the app's uses (ai.ModelsApp:
	// each for every role that runs it), as bonsaiai models prepare MODEL... does.
	Models []string
	// Out is where the list is written at the end (nil: the standard output), Log where the
	// progress is (nil: the standard error), In where a license's acceptance is read from (nil:
	// the standard input).
	Out, Log io.Writer
	In       *os.File
}

// Download downloads the app's models that are not here and converts their programs, without
// loading them: no NPU is needed, and the app then starts without the network.
func Download(ctx context.Context, app *ai.App, o PrepareOptions) error {
	return prepare(ctx, app, o, true)
}

// Prepare downloads and converts as Download does, then loads each model once on this
// machine's NPU, which compiles its programs for it, so that the app's first run does not wait
// for that.
func Prepare(ctx context.Context, app *ai.App, o PrepareOptions) error {
	return prepare(ctx, app, o, false)
}

func prepare(ctx context.Context, app *ai.App, c PrepareOptions, noCompile bool) error {
	if c.Out == nil {
		c.Out = os.Stdout
	}
	if c.Log == nil {
		c.Log = os.Stderr
	}
	if c.In == nil {
		c.In = os.Stdin
	}
	out := c.Log
	if len(c.Models) > 0 {
		a, err := ai.ModelsApp(app, c.Models...)
		if err != nil {
			return err
		}
		app = a
	}
	p, err := app.Plan(ctx)
	if err != nil {
		return err
	}
	// Run shows what it does on the log as bonsaiai's commands do (Plan.Quiet): the stages with
	// their times, the downloads' and programs' bars, the logs in gray
	p.NoCompile, p.Log, p.Brief = noCompile, c.Log, c.Quiet
	if !noCompile && p.Target() == "" {
		fmt.Fprintln(out, "no NPU that runs the models was found here: downloading and converting only")
	}
	if err := confirm(p, c, out); err != nil {
		return err
	}
	if err := licenses(p, c, out); err != nil {
		return err
	}
	if err := p.Run(ctx, nil); err != nil {
		return err
	}
	WritePlan(c.Out, app, p)
	return nil
}

// Ensure makes the app's models that are not here ready for a command that runs them next: it
// shows what they take and asks as Download does (o.Yes, o.Confirm), then downloads and converts
// what is missing, and writes nothing when everything is here. It leaves the compiling to the command's first load (open the Runtime with
// ai.CompileOnLoad), so that a model is loaded once, not once to compile it and once to run it.
func Ensure(ctx context.Context, app *ai.App, o PrepareOptions) error {
	return aiensure.Ensure(ctx, app, aiensure.Options{AcceptLicenses: o.AcceptLicenses, Yes: o.Yes, Before: o.Confirm, Quiet: o.Quiet, Log: o.Log, In: o.In})
}

// ErrDeclined is Download's and Prepare's error when the user answers no to the question of
// Confirm: nothing was downloaded.
var ErrDeclined = aiensure.ErrDeclined

// Confirm shows what making the plan's models that are not here ready takes, each model's
// download and disk and what they come to (ai.Plan.Need), on out, and asks whether to go on when
// in is a terminal and o.Yes is false: ErrDeclined unless the answer is yes. Off a terminal it
// only shows them; when every model is here it does nothing. Download and Prepare call it
// before they download (or o.Confirm in its place); an app that runs Plan.Run itself calls it
// first.
func Confirm(p *ai.Plan, o PrepareOptions, out io.Writer) error {
	if o.In == nil {
		o.In = os.Stdin
	}
	if out == nil {
		out = os.Stderr
	}
	return aiensure.Confirm(p, o.Yes, o.In, out)
}

// confirm is prepare's question: o.Confirm, else Confirm.
func confirm(p *ai.Plan, o PrepareOptions, out io.Writer) error {
	if o.Confirm == nil {
		return Confirm(p, o, out)
	}
	if p.Ready() {
		return nil
	}
	if _, err := aiensure.Room(p); err != nil {
		return err
	}
	return o.Confirm(p)
}

// licenses shows the licenses of the models to download that ask to be accepted, and accepts
// them: by AcceptLicenses, else by asking on a terminal (aiensure.Licenses).
func licenses(p *ai.Plan, c PrepareOptions, out io.Writer) error {
	return aiensure.Licenses(p, c.AcceptLicenses, c.In, out)
}

// StatusOptions are how Status writes.
type StatusOptions struct {
	// JSON writes all that was read as JSON.
	JSON bool
	// Watch shows it again every this long until ctx ends: on a terminal as top does.
	Watch time.Duration
	// Wake opens the NPU and asks it too (its driver's and firmware's details): on Linux this
	// wakes a sleeping NPU for a few seconds.
	Wake bool
}

// Status writes the NPU's status on the standard output, as bonsaiai status does: the device, its
// driver and firmware, how busy it is, its power, the processes that use it and the memory
// each holds, and the app's cache of models. It reads the devices with the engine (import _
// "github.com/shibukawa/bonsaiai/ai/engine").
func Status(ctx context.Context, app *ai.App, o StatusOptions) error {
	return npustatus.Cmd{JSON: o.JSON, Watch: o.Watch, Wake: o.Wake, Store: app.Store.Models}.Run(ctx)
}

// Usage is the help of the commands Run takes, for an app's own help.
const Usage = `  models [--json]                          the models the app uses and its network: which are here,
                                           what they take to download and running, their licenses
  models download [--accept-license] [-y] [-q] [MODEL...]
                                           take what is not here from the sources (no NPU needed);
                                           with MODELs, those models of the definitions
  models prepare [--accept-license] [-y] [-q] [MODEL...]
                                           download as above, and compile for this machine's NPU;
                                           both show the sizes first and ask (-y: do not ask);
                                           the app then runs without the network
  models env [--json]                      the settings the models are prepared and run with
                                           (bonsaiaid's), and what the shell sets that is not used
  status [--json] [-w EVERY] [--wake]      this machine's NPU: the device, how busy it is, what uses it`

// Run runs the command the arguments name, for an app that parses its command line itself:
// "models" (with "list", "download", "prepare" or "env"; "compile" is prepare) and "status", with their
// flags (Usage). handled is false, and nothing is done, when the arguments begin with neither:
// they are the app's own.
func Run(ctx context.Context, app *ai.App, args []string) (handled bool, err error) {
	if len(args) == 0 {
		return false, nil
	}
	fs := flag.NewFlagSet(app.Name+" "+args[0], flag.ContinueOnError)
	switch args[0] {
	case "status":
		var o StatusOptions
		fs.BoolVar(&o.JSON, "json", false, "write all that was read as JSON")
		fs.DurationVar(&o.Watch, "w", 0, "show it again every this long (2s)")
		fs.BoolVar(&o.Wake, "wake", false, "open the NPU and ask it too")
		if err := fs.Parse(args[1:]); err != nil {
			return true, err
		}
		return true, Status(ctx, app, o)
	case "models":
		sub, rest := "list", args[1:]
		if len(rest) > 0 && !strings.HasPrefix(rest[0], "-") {
			sub, rest = rest[0], rest[1:]
		}
		var (
			lo ListOptions
			po PrepareOptions
			eo EnvOptions
		)
		switch sub {
		case "list":
			fs.BoolVar(&lo.JSON, "json", false, "write the plan as JSON")
		case "env":
			fs.BoolVar(&eo.JSON, "json", false, "write the settings as JSON")
		case "download", "prepare", "compile":
			fs.BoolVar(&po.AcceptLicenses, "accept-license", false, "accept the licenses that ask to be accepted")
			fs.BoolVar(&po.Yes, "y", false, "go on without asking after the sizes are shown")
			fs.BoolVar(&po.Quiet, "q", false, "only the stages")
		default:
			return true, fmt.Errorf("%s models: no command %q (list, download, prepare, env)", app.Name, sub)
		}
		if err := fs.Parse(rest); err != nil {
			return true, err
		}
		po.Models = fs.Args()
		switch sub {
		case "list":
			return true, List(ctx, app, lo)
		case "download":
			return true, Download(ctx, app, po)
		case "env":
			return true, Env(ctx, app, eo)
		}
		return true, Prepare(ctx, app, po)
	}
	return false, nil
}
