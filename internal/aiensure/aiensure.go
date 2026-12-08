// Package aiensure makes an app's models ready before a command runs them, as ai/cli's Ensure
// does, without ai/cli's status of the NPU (internal/npustatus), which reads the NPU in this
// process: bonsaiai-chat goes through bonsaiaid alone (docs/design/bonsaiaid.md, "Clients without the
// engine") and imports this. ai/cli's Ensure and its licenses are these.
package aiensure

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
)

// Options are ai/cli's PrepareOptions that Ensure reads.
type Options struct {
	// AcceptLicenses accepts the licenses that ask to be accepted (they are shown); without it
	// they are asked for when In is a terminal, and refused otherwise.
	AcceptLicenses bool
	// Quiet leaves out the lines of the downloads and conversions.
	Quiet bool
	// Log is where the progress is written (nil: the standard error), In where a license's
	// acceptance is read from (nil: the standard input).
	Log io.Writer
	In  *os.File
	// Prepare makes what is not here ready, as "models prepare" does: without it a model that
	// is not ready is an error (NotPrepared), unless this machine is a builder (store.Builder),
	// which prepares it as before.
	Prepare bool
	// Yes goes on without asking: without it, what the models that are not here take is shown
	// and a terminal is asked whether to download them (Confirm).
	Yes bool
	// Before is called with the plan when a model is not here, before its licenses are asked
	// and it is downloaded and converted, in place of Confirm: a command says there what that
	// takes (the items' Download and Disk), or asks in its own way; its error ends Ensure.
	Before func(*ai.Plan) error
}

// Ensure makes the app's models that are not here ready for a command that runs them next: it
// shows what they take and asks whether to go on (Confirm, or Before), then downloads and
// converts what is missing; it writes nothing when everything is here. It leaves the compiling
// to the command's first load (ai.CompileOnLoad).
func Ensure(ctx context.Context, app *ai.App, o Options) error {
	if o.Log == nil {
		o.Log = os.Stderr
	}
	if o.In == nil {
		o.In = os.Stdin
	}
	// from what is here first: a run of models that are ready asks no source
	p, err := app.PlanHere(ctx)
	if err != nil {
		return err
	}
	if p.Ready() {
		return nil
	}
	if !p.Builder() && !o.Prepare {
		// prepare, then run (ai/offline.go): a run downloads and converts nothing
		return ensureOwn(ctx, app, p, o)
	}
	// what is not here is taken from the sources: what that takes, from them (a spinner while
	// they are asked: a source on the network, a NAS of a .local name, may take a while)
	stop := lookingUp(o.Log)
	p, err = app.Plan(ctx)
	stop()
	if err != nil {
		return err
	}
	if p.Ready() {
		return nil
	}
	before := o.Before
	if before == nil {
		before = func(p *ai.Plan) error { return Confirm(p, o.Yes, o.In, o.Log) }
	} else if _, err := Room(p); err != nil {
		return err
	}
	if err := before(p); err != nil {
		return err
	}
	p.NoCompile, p.Log, p.Brief = true, o.Log, o.Quiet
	if err := Licenses(p, o.AcceptLicenses, o.In, o.Log); err != nil {
		return err
	}
	return p.Run(ctx, nil)
}

// lookingUp shows a spinner on w, a terminal, while the sources are asked what the models take;
// the function it returns erases it, for the lines that say it.
func lookingUp(w io.Writer) (stop func()) {
	if !console.Live(w) {
		return func() {}
	}
	end := console.Spin(w, "looking the models up in the sources")
	return func() {
		end()
		io.WriteString(w, "\r\x1b[K")
	}
}

// ensureOwn is Ensure on a machine that is no builder, for a plan that is not ready. The models
// the command's flags made (the app's own definitions: an export's directory, --threads, --cpu,
// --context, ...) are made ready from what is here, with no source reached and nothing
// converted (ai.Plan.Local): no "models prepare" names them, and what they are made of is here
// once the model they extend is prepared. A model of the definitions that is not ready, or
// one of the command's own that what is here does not make, is a NotPreparedError.
func ensureOwn(ctx context.Context, app *ai.App, p *ai.Plan, o Options) error {
	own := map[string]ai.Definition{}
	for _, d := range app.Store.Definitions {
		own[d.ID()] = d
	}
	e := &NotPreparedError{App: app.Name}
	all := true
	for _, it := range p.Items {
		if it.Ready || slices.Contains(e.Models, it.Model) {
			continue
		}
		e.Models = append(e.Models, it.Model)
		d, ok := own[it.Model]
		switch {
		case !ok:
			all = false
			e.Prepare = append(e.Prepare, it.Model)
		case d.Settings[ai.ExportSetting] != "":
			// an export the definitions pin by name (ai.PinnedExport): "models prepare" takes it
			if x := d.Settings[ai.ExportSetting]; !slices.Contains(e.Prepare, x) {
				e.Prepare = append(e.Prepare, x)
			}
		case d.Base() != "" && len(d.Programs) == 0 && !slices.Contains(e.Prepare, d.Base()):
			// made of the model it extends: that one is what "models prepare" takes
			e.Prepare = append(e.Prepare, d.Base())
		}
	}
	if !all {
		return e
	}
	if err := Licenses(p, o.AcceptLicenses, o.In, o.Log); err != nil {
		return err
	}
	p.NoCompile, p.Quiet, p.Local = true, true, true
	if err := p.Run(ctx, nil); err != nil {
		if ctx.Err() != nil {
			return err
		}
		// what is not here, without the plan's words around it when that is all it says
		e.Err = err
		if nh := (*ai.NotHereError)(nil); errors.As(err, &nh) {
			e.Err = nh
		}
		return e
	}
	return nil
}

// NotPreparedError is a command's model that is not ready on a machine that is no builder: it is
// prepared first (bonsaiai models prepare, or the command's own models prepare), and runs without
// the network after.
type NotPreparedError struct {
	App    string   // the command
	Models []string // the models not ready
	// Prepare are the models of the definitions that "models prepare" takes for them: Models,
	// but for a model the command's flags made the one it extends (none for one made of files
	// of the user's own)
	Prepare []string
	// Err is why what is here does not make a model of the command's flags ready (nil for a
	// model of the definitions, which is not looked for here)
	Err error
}

func (e *NotPreparedError) Error() string {
	names := strings.Join(e.Models, " ")
	if e.Err == nil {
		return fmt.Sprintf("%s: %s %s not prepared on this machine: prepare %s first (bonsaiai models prepare %s), then it runs without the network",
			e.App, names, plural(len(e.Models), "is", "are"), plural(len(e.Models), "it", "them"), strings.Join(e.Prepare, " "))
	}
	msg := fmt.Sprintf("%s: %s (%s) %s not prepared on this machine, and what is here does not make %s ready: %v",
		e.App, names, plural(len(e.Models), "a model the flags make", "models the flags make"), plural(len(e.Models), "is", "are"), plural(len(e.Models), "it", "them"), e.Err)
	if len(e.Prepare) > 0 {
		msg += fmt.Sprintf(" (bonsaiai models prepare %s prepares what %s made of)", strings.Join(e.Prepare, " "), plural(len(e.Models), "it is", "they are"))
	}
	return msg
}

func (e *NotPreparedError) Unwrap() error { return e.Err }

func plural(n int, one, many string) string {
	if n == 1 {
		return one
	}
	return many
}

// NotPrepared is the NotPreparedError of plan p's models that are not ready.
func NotPrepared(app *ai.App, p *ai.Plan) error {
	e := &NotPreparedError{App: app.Name}
	for _, it := range p.Items {
		if !it.Ready && !slices.Contains(e.Models, it.Model) {
			e.Models = append(e.Models, it.Model)
		}
	}
	e.Prepare = e.Models
	return e
}

// ErrDeclined is Confirm's error when the user does not want the models downloaded.
var ErrDeclined = errors.New("nothing was downloaded: declined")

// Confirm shows what making the plan's models that are not here ready takes (Plan.Need): each
// model's download and disk, what they come to, and the free disk that needs at once, with the
// disk's free space now and after; short of the free space to keep (Room) it stops there with
// Room's error. Then it asks whether to go on, when in is a terminal and yes is false:
// ErrDeclined unless the answer is yes. Off a terminal (a script) it only shows them. It shows and asks nothing when every
// model is here.
func Confirm(p *ai.Plan, yes bool, in *os.File, out io.Writer) error {
	n := p.Need()
	if len(n.Models) == 0 {
		return nil
	}
	fmt.Fprintln(out, "Not here yet:")
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	seen := map[string]bool{}
	for _, it := range p.Items {
		if it.Ready || seen[it.Model] {
			continue
		}
		seen[it.Model] = true
		fmt.Fprintf(tw, "  %s\t%s\t%s\n", it.Model, sizeOr(it.Download, "to download", "no download"), sizeOr(it.Disk, "on the disk", "disk not known"))
	}
	tw.Flush()
	them := "them"
	if len(n.Models) == 1 {
		them = "it"
	}
	switch {
	case n.DownloadBytes > 0 && n.DiskBytes > 0:
		fmt.Fprintf(out, "About %s to download, %s kept on the disk; about %s of the disk free needed while %s made ready.\n",
			cache.FormatSize(n.DownloadBytes), cache.FormatSize(n.DiskBytes), cache.FormatSize(n.FreeBytes), map[string]string{"it": "it is", "them": "they are"}[them])
	case n.DownloadBytes > 0:
		fmt.Fprintf(out, "About %s to download, and more of the disk free to make %s ready.\n", cache.FormatSize(n.DownloadBytes), them)
	case n.DiskBytes > 0:
		fmt.Fprintf(out, "Nothing to download; about %s of the disk free needed to make %s ready.\n", cache.FormatSize(n.FreeBytes), them)
	}
	d, err := Room(p)
	if d.Root != "" {
		fmt.Fprintf(out, "%s free on the disk of %s, about %s left after (%s kept free).\n", cache.FormatSize(d.Free), d.Root, cache.FormatSize(d.Left()), cache.FormatSize(d.Keep))
	}
	if err != nil {
		return err
	}
	if yes || !console.Terminal(in) {
		return nil
	}
	what := "Download " + them + "?"
	if n.DownloadBytes == 0 {
		what = "Make " + them + " ready?"
	}
	fmt.Fprint(out, what+" [y/N] ")
	line, _ := bufio.NewReader(in).ReadString('\n')
	if a := strings.ToLower(strings.TrimSpace(line)); a != "y" && a != "yes" {
		return ErrDeclined
	}
	return nil
}

// Disk is the disk the cache is on, as Room reads it before a prepare.
type Disk struct {
	Root string // the cache's root ("" when the disk did not say)
	Free int64  // free to this user now
	Need int64  // what the models not here take of it at once (ai.Need.FreeBytes)
	Keep int64  // what is to be left free (cache.KeepFree)
	Why  string // why Keep
}

// Left is what is left free once the models are ready.
func (d Disk) Left() int64 { return d.Free - d.Need }

// Room reads the disk the cache is on and checks that making the plan's models that are not here
// ready leaves it cache.KeepFree: on macOS 25 GB (cache.PurgeFree), below which macOS purges the
// Neural Engine's compiled programs and they compile again. Short of it, the error (wrapping
// cache.ErrNoRoom) says how much and what frees room, and nothing is to be downloaded. A disk that
// does not say is no error. Confirm calls it; a command that asks in its own way (Options.Before,
// ai/cli's PrepareOptions.Confirm) gets it called before.
func Room(p *ai.Plan) (Disk, error) {
	n := p.Need()
	if len(n.Models) == 0 {
		return Disk{}, nil
	}
	root := cache.Root()
	free, total, err := cache.DiskSpace(root)
	if err != nil {
		return Disk{}, nil
	}
	keep, why, err := cache.KeepFree(total)
	if err != nil {
		return Disk{}, err
	}
	d := Disk{Root: root, Free: free, Need: n.FreeBytes, Keep: keep, Why: why}
	if keep <= 0 || d.Left() >= keep {
		return d, nil
	}
	return d, fmt.Errorf("%w: %s free on the disk of %s, and making %s ready takes about %s, which would leave %s: less than %s (%s). Free %s first (bonsaiai cache prune, or bonsaiai cache ls for what is there), or move the cache (%s)",
		cache.ErrNoRoom, cache.FormatSize(free), root, strings.Join(n.Models, " "), cache.FormatSize(d.Need), cache.FormatSize(d.Left()), cache.FormatSize(keep), why,
		cache.FormatSize(keep-d.Left()), cache.RootEnv)
}

// sizeOr is "about N what", or none when n is not known.
func sizeOr(n int64, what, none string) string {
	if n <= 0 {
		return none
	}
	return "about " + cache.FormatSize(n) + " " + what
}

// Licenses shows the licenses of the models to download that ask to be accepted, and accepts
// them: by accept, else by asking on a terminal (in).
func Licenses(p *ai.Plan, accept bool, in *os.File, out io.Writer) error {
	missing := map[string]bool{}
	for _, it := range p.Items {
		if !it.Ready {
			missing[it.Model] = true
		}
	}
	var ask []ai.License
	for _, l := range p.Licenses() {
		if missing[l.Model] && l.Accept && !l.Accepted {
			ask = append(ask, l)
		}
	}
	if len(ask) == 0 {
		return nil
	}
	for _, l := range ask {
		terms := ""
		if l.Terms != "" {
			terms = ": " + l.Terms
		}
		fmt.Fprintf(out, "%s is under the %s license%s\n  %s\n", l.Model, l.ID, terms, l.URL)
	}
	if !accept {
		if !console.Terminal(in) {
			return errors.New("these licenses ask to be accepted before the models are downloaded: accept them (--accept-license)")
		}
		fmt.Fprint(out, "Accept? [y/N] ")
		line, _ := bufio.NewReader(in).ReadString('\n')
		if a := strings.ToLower(strings.TrimSpace(line)); a != "y" && a != "yes" {
			return errors.New("the licenses were not accepted")
		}
	}
	p.AcceptLicenses = true
	return nil
}

// ResolveOptions configures how ResolveUse reports missing models or resolved family/use names.
type ResolveOptions struct {
	// ListCommand is the command shown in the final error when no model matches; if it contains
	// "%s", the role's primary kind is formatted into it.
	ListCommand string
	// ErrOut receives the list header and models on NoModelError (nil defaults to os.Stderr).
	ErrOut io.Writer
	// List writes the available models of kind to w when no model matches.
	List func(w io.Writer, kind string) error
}

// ResolveUse normalizes u against cat (ai.Normalize). On NoModelError it lists the available
// models of u's primary kind and returns a formatted error mentioning o.ListCommand.
func ResolveUse[T io.Closer](cat *ai.Catalog, u ai.Use[T], o ResolveOptions, onPicked func(resolved ai.Use[T]) error) (ai.Use[T], []ai.Definition, error) {
	n, def, err := ai.Normalize(cat, u)
	if e := (*ai.NoModelError)(nil); errors.As(err, &e) {
		kind := u.Kinds()[0]
		out := o.ErrOut
		if out == nil {
			out = os.Stderr
		}
		fmt.Fprintf(out, "no %s model %q; the %s models of the definitions:\n\n", kind, e.Name, kind)
		if o.List != nil {
			if lerr := o.List(out, kind); lerr != nil {
				return u, nil, lerr
			}
		}
		fmt.Fprintln(out)
		hint := o.ListCommand
		if strings.Contains(hint, "%s") {
			hint = fmt.Sprintf(hint, kind)
		}
		return u, nil, fmt.Errorf("no %s model, family or use %q (%s shows them)", kind, e.Name, hint)
	}
	if err != nil {
		return u, nil, err
	}
	if def != nil {
		return n, []ai.Definition{*def}, nil
	}
	if onPicked != nil {
		if err := onPicked(n); err != nil {
			return u, nil, err
		}
	}
	return n, nil, nil
}
