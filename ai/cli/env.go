package cli

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/shibukawa/hwnpu/ai"
	"github.com/shibukawa/hwnpu/internal/daemon"
	"github.com/shibukawa/hwnpu/internal/envfile"
)

// EnvOptions are the options of Env.
type EnvOptions struct {
	// JSON writes the settings as JSON.
	JSON bool
	// Out is where they are written (default: the standard output).
	Out io.Writer
}

// envJSON is Env's JSON.
type envJSON struct {
	App string `json:"app"`
	// Through is who prepares and runs the models: "hwnpud", or "here" (HWNPU_DAEMON=off, or
	// auto with hwnpud not answering or of other settings).
	Through string `json:"through"`
	// Error is why hwnpud did not answer, "" when it did or was not asked.
	Error string `json:"error,omitempty"`
	// PID and Service are hwnpud's, when it prepares and runs them.
	PID     int    `json:"pid,omitempty"`
	Service string `json:"service,omitempty"`
	// Settings are the settings in effect: hwnpud's when it prepares and runs the models, this
	// process's otherwise. Passwords in URLs are taken out, credentials shown only as set.
	Settings map[string]string `json:"settings"`
	// Files are the .env files hwnpud reads.
	Files []string `json:"files,omitempty"`
	// Builder is whether what the sources lack is converted (a source written back to), and
	// Writebacks those sources.
	Builder    bool     `json:"builder"`
	Writebacks []string `json:"writebacks,omitempty"`
	// Unused are the variables this process has that hwnpud does not take (set in the shell
	// alone, or otherwise there): only their names.
	Unused []string `json:"unused,omitempty"`
}

// Env writes the settings the app's models are prepared and run with, as go env does Go's.
// Through hwnpud they are hwnpud's (from the .env files it reads, docs/design/hwnpud.md,
// Settings), not the shell's: the variables the shell sets that hwnpud does not take are named,
// with the key that gives hwnpud them, but their values are not shown. Passwords in URLs are taken
// out, and credentials shown only as set.
func Env(ctx context.Context, app *ai.App, o EnvOptions) error {
	out := cmp.Or[io.Writer](o.Out, os.Stdout)
	here := daemon.LocalSettings()
	j := envJSON{App: app.Name, Through: "here", Settings: here}
	mode := daemon.Mode(daemon.DefaultMode())
	if mode != "off" {
		hctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		h, err := daemon.NewClient("").Hello(hctx)
		cancel()
		if err == nil && h.Protocol != daemon.Protocol {
			err = fmt.Errorf("hwnpud speaks protocol %d, this client %d", h.Protocol, daemon.Protocol)
		}
		var unused []string
		for _, m := range daemon.Compare(here, h.Settings) {
			if m.Here != "" {
				unused = append(unused, m.Name)
			}
		}
		switch {
		case err != nil:
			j.Error = err.Error()
		// with auto, a client of other settings runs here with its own (daemon.Use)
		case mode == "on" || len(daemon.Compare(here, h.Settings)) == 0:
			j.Through, j.PID, j.Service, j.Files, j.Unused = "hwnpud", h.PID, h.Service, h.Files, unused
			j.Settings = h.Settings
			if j.Settings == nil {
				j.Settings = map[string]string{}
			}
		}
	}
	j.Writebacks = daemon.Writebacks(j.Settings)
	j.Builder = len(j.Writebacks) > 0
	if o.JSON {
		e := json.NewEncoder(out)
		e.SetIndent("", "  ")
		e.SetEscapeHTML(false) // the URLs' &
		return e.Encode(j)
	}
	writeEnv(out, j, mode)
	return nil
}

func writeEnv(out io.Writer, j envJSON, mode string) {
	switch {
	case j.Through == "hwnpud":
		who := "hwnpud"
		if j.PID != 0 {
			who = fmt.Sprintf("hwnpud (pid %d", j.PID)
			if j.Service != "" {
				who += ", " + j.Service
			}
			who += ")"
		}
		files := j.Files
		if len(files) == 0 {
			files = []string{envfile.UserFile()}
		}
		fmt.Fprintf(out, "%s prepares and runs the models, with the settings of %s:\n", who, strings.Join(files, ", "))
	case mode == "off":
		fmt.Fprintf(out, "%s prepares and runs the models in its own process (%s=off), with these settings:\n", j.App, daemon.ModeEnv)
	case j.Error != "":
		fmt.Fprintf(out, "hwnpud does not answer (%s); %s prepares and runs the models in its own process, with these settings:\n", j.Error, j.App)
	default:
		fmt.Fprintf(out, "%s prepares and runs the models in its own process (%s=auto: hwnpud's settings differ), with these settings:\n", j.App, daemon.ModeEnv)
	}
	writeSettings(out, j.Settings)
	if j.Builder {
		fmt.Fprintf(out, "\nwhat the sources lack is converted here and put in %s\n", strings.Join(j.Writebacks, ", "))
	} else {
		fmt.Fprintf(out, "\nnothing is converted: only what the sources hold is taken (no source with ?writeback=true)\n")
	}
	if len(j.Unused) > 0 {
		fmt.Fprintf(out, "\nset in this shell, not used (hwnpud does not read the shell):\n")
		tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
		for _, n := range j.Unused {
			fix := "hwnpud does not take it"
			if k, ok := envfile.KeyOf(n); ok {
				verb := "set"
				if k.List() {
					verb = "add"
				}
				fix = fmt.Sprintf("hwnpu config %s %s VALUE gives it to hwnpud", verb, k.Name)
			}
			fmt.Fprintf(tw, "  %s\t%s\n", n, fix)
		}
		tw.Flush()
	}
}

// writeSettings writes the settings by name.
func writeSettings(out io.Writer, settings map[string]string) {
	var names []string
	for k := range settings {
		names = append(names, k)
	}
	slices.Sort(names)
	if len(names) == 0 {
		fmt.Fprintln(out, "  nothing set")
		return
	}
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	for _, k := range names {
		fmt.Fprintf(tw, "  %s\t%s\n", k, cmp.Or(settings[k], `""`))
	}
	tw.Flush()
}
