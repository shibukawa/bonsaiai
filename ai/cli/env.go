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

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/aieng"
	"github.com/shibukawa/bonsaiai/internal/daemon"
	"github.com/shibukawa/bonsaiai/internal/envfile"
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
	// Through is who prepares and runs the models: "bonsaiaid", or "here" (BONSAIAI_DAEMON=off, or
	// auto with bonsaiaid not answering or of other settings).
	Through string `json:"through"`
	// Error is why bonsaiaid did not answer, "" when it did or was not asked.
	Error string `json:"error,omitempty"`
	// PID and Service are bonsaiaid's, when it prepares and runs them.
	PID     int    `json:"pid,omitempty"`
	Service string `json:"service,omitempty"`
	// Settings are the settings in effect: bonsaiaid's when it prepares and runs the models, this
	// process's otherwise. Passwords in URLs are taken out, credentials shown only as set.
	Settings map[string]string `json:"settings"`
	// Files are the .env files bonsaiaid reads.
	Files []string `json:"files,omitempty"`
	// Builder is whether what the sources lack is converted (a source written back to), and
	// Writebacks those sources.
	Builder    bool     `json:"builder"`
	Writebacks []string `json:"writebacks,omitempty"`
	// Unused are the variables this process has that bonsaiaid does not take (set in the shell
	// alone, or otherwise there): only their names.
	Unused []string `json:"unused,omitempty"`
}

// Env writes the settings the app's models are prepared and run with, as go env does Go's.
// Through bonsaiaid they are bonsaiaid's (from the .env files it reads, docs/design/bonsaiaid.md,
// Settings), not the shell's: the variables the shell sets that bonsaiaid does not take are named,
// with the key that gives bonsaiaid them, but their values are not shown. Passwords in URLs are taken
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
			err = fmt.Errorf("bonsaiaid speaks protocol %d, this client %d", h.Protocol, daemon.Protocol)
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
			j.Through, j.PID, j.Service, j.Files, j.Unused = "bonsaiaid", h.PID, h.Service, h.Files, unused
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

// noEngine is why a process without the engine runs no model itself.
const noEngine = `it links no engine to run them in its own process (import _ "github.com/shibukawa/bonsaiai/ai/engine")`

func writeEnv(out io.Writer, j envJSON, mode string) {
	switch {
	case j.Through == "bonsaiaid":
		who := "bonsaiaid"
		if j.PID != 0 {
			who = fmt.Sprintf("bonsaiaid (pid %d", j.PID)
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
	// the app runs its models in its own process only with the engine linked, and never with on
	case mode == "off" && aieng.E == nil:
		fmt.Fprintf(out, "%s cannot prepare or run the models with %s=off: %s. Its settings:\n", j.App, daemon.ModeEnv, noEngine)
	case mode == "off":
		fmt.Fprintf(out, "%s prepares and runs the models in its own process (%s=off), with these settings:\n", j.App, daemon.ModeEnv)
	case j.Error != "" && mode == "on":
		fmt.Fprintf(out, "bonsaiaid does not answer (%s), and %s runs no model without it (%s=on). Its settings:\n", j.Error, j.App, daemon.ModeEnv)
	case j.Error != "" && aieng.E == nil:
		fmt.Fprintf(out, "bonsaiaid does not answer (%s), and %s cannot prepare or run the models: %s. Its settings:\n", j.Error, j.App, noEngine)
	case j.Error != "":
		fmt.Fprintf(out, "bonsaiaid does not answer (%s); %s prepares and runs the models in its own process, with these settings:\n", j.Error, j.App)
	case aieng.E == nil:
		fmt.Fprintf(out, "bonsaiaid's settings differ (%s=auto), and %s cannot prepare or run the models: %s. Its settings:\n", daemon.ModeEnv, j.App, noEngine)
	default:
		fmt.Fprintf(out, "%s prepares and runs the models in its own process (%s=auto: bonsaiaid's settings differ), with these settings:\n", j.App, daemon.ModeEnv)
	}
	writeSettings(out, j.Settings)
	if j.Builder {
		fmt.Fprintf(out, "\nwhat the sources lack is converted here and put in %s\n", strings.Join(j.Writebacks, ", "))
	} else {
		fmt.Fprintf(out, "\nnothing is converted: only what the sources hold is taken (no source with ?writeback=true)\n")
	}
	if len(j.Unused) > 0 {
		fmt.Fprintf(out, "\nset in this shell, not used (bonsaiaid does not read the shell):\n")
		tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
		for _, n := range j.Unused {
			fix := "bonsaiaid does not take it"
			if k, ok := envfile.KeyOf(n); ok {
				verb := "set"
				if k.List() {
					verb = "add"
				}
				fix = fmt.Sprintf("bonsaiai config %s %s VALUE gives it to bonsaiaid", verb, k.Name)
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
