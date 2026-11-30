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
	// auto with no hwnpud answering).
	Through string `json:"through"`
	// Error is why hwnpud did not answer, "" when it did or was not asked.
	Error  string   `json:"error,omitempty"`
	Hwnpud *envSide `json:"hwnpud,omitempty"`
	Here   envSide  `json:"here"`
	Differ []string `json:"differ,omitempty"`
}

// envSide is one side's settings.
type envSide struct {
	PID      int               `json:"pid,omitempty"`
	Service  string            `json:"service,omitempty"`
	Settings map[string]string `json:"settings"`
	Files    []string          `json:"files,omitempty"`
	// Builder is whether it converts what the sources lack (a source written back to), and
	// Writebacks those sources.
	Builder    bool     `json:"builder"`
	Writebacks []string `json:"writebacks,omitempty"`
}

func side(settings map[string]string) envSide {
	w := daemon.Writebacks(settings)
	return envSide{Settings: settings, Builder: len(w) > 0, Writebacks: w}
}

// Env writes the settings the app's models are prepared and run with, as go env does Go's:
// where the models are and come from (hwnpud's, from the .env files it reads, as it prepares
// and runs them) beside this process's own (its shell and .env files), with those that differ
// marked. hwnpud's are the ones used (docs/design/hwnpud.md, Settings): one set in the shell
// alone (~/.zprofile) does not reach it. Passwords in URLs are taken out, and credentials shown
// only as set.
func Env(ctx context.Context, app *ai.App, o EnvOptions) error {
	out := cmp.Or[io.Writer](o.Out, os.Stdout)
	j := envJSON{App: app.Name, Through: "here", Here: side(daemon.LocalSettings())}
	mode := daemon.Mode(daemon.DefaultMode())
	if mode != "off" {
		hctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		h, err := daemon.NewClient("").Hello(hctx)
		cancel()
		switch {
		case err != nil:
			j.Error = err.Error()
		case h.Protocol != daemon.Protocol:
			j.Error = fmt.Sprintf("hwnpud speaks protocol %d, this client %d", h.Protocol, daemon.Protocol)
		default:
			s := side(h.Settings)
			if s.Settings == nil {
				s.Settings = map[string]string{}
			}
			s.PID, s.Service, s.Files = h.PID, h.Service, h.Files
			j.Hwnpud = &s
			for _, m := range daemon.Compare(j.Here.Settings, h.Settings) {
				j.Differ = append(j.Differ, m.Name)
			}
			// with auto, a client of other settings runs here (daemon.Use)
			if mode == "on" || len(j.Differ) == 0 {
				j.Through = "hwnpud"
			}
		}
	}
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
	builder := func(s envSide) string {
		if s.Builder {
			return "converts what the sources lack and puts it in " + strings.Join(s.Writebacks, ", ")
		}
		return "converts nothing: takes only what the sources hold (no source with ?writeback=true)"
	}
	if j.Hwnpud == nil {
		switch {
		case mode == "off":
			fmt.Fprintf(out, "%s prepares and runs the models in its own process (%s=off), with these settings:\n", j.App, daemon.ModeEnv)
		case j.Error != "":
			fmt.Fprintf(out, "hwnpud does not answer (%s); %s's own settings:\n", j.Error, j.App)
		}
		writeSettings(out, nil, j.Here.Settings, nil)
		fmt.Fprintf(out, "\nthis process %s\n", builder(j.Here))
		return
	}
	who := "hwnpud"
	if j.Hwnpud.PID != 0 {
		who = fmt.Sprintf("hwnpud (pid %d", j.Hwnpud.PID)
		if j.Hwnpud.Service != "" {
			who += ", " + j.Hwnpud.Service
		}
		who += ")"
	}
	if j.Through == "hwnpud" {
		fmt.Fprintf(out, "%s prepares and runs the models, with its settings, not this shell's:\n", who)
	} else {
		fmt.Fprintf(out, "%s runs the models in its own process (%s=auto: %s's settings differ):\n", j.App, daemon.ModeEnv, who)
	}
	writeSettings(out, j.Hwnpud.Settings, j.Here.Settings, j.Differ)
	files := j.Hwnpud.Files
	if len(files) == 0 {
		files = []string{envfile.UserFile()}
	}
	fmt.Fprintf(out, "\nhwnpud reads %s\n", strings.Join(files, ", "))
	fmt.Fprintf(out, "hwnpud %s\n", builder(*j.Hwnpud))
	switch {
	case j.Here.Builder && !j.Hwnpud.Builder:
		fmt.Fprintf(out, "this shell would convert them (%s has ?writeback=true), but hwnpud does not see it\n", strings.Join(j.Here.Writebacks, ", "))
	case !j.Here.Builder && j.Hwnpud.Builder:
		fmt.Fprintf(out, "this shell would convert nothing; hwnpud's settings are used\n")
	}
	if len(j.Differ) > 0 && j.Through == "hwnpud" {
		fmt.Fprintf(out, "\n* differs: hwnpud's is used. hwnpu config set|add KEY VALUE writes it where hwnpud reads it (hwnpu config keys; hwnpu config list)\n")
	}
}

// writeSettings writes the settings by name: hwnpud's and this process's when there is a hwnpud
// (there not nil), this process's alone otherwise.
func writeSettings(out io.Writer, there, here map[string]string, differ []string) {
	var names []string
	for k := range here {
		names = append(names, k)
	}
	for k := range there {
		if _, ok := here[k]; !ok {
			names = append(names, k)
		}
	}
	slices.Sort(names)
	if len(names) == 0 {
		fmt.Fprintln(out, "  nothing set")
		return
	}
	show := func(m map[string]string, k string) string {
		if v, ok := m[k]; ok {
			return cmp.Or(v, `""`)
		}
		return "-"
	}
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	if there == nil {
		for _, k := range names {
			fmt.Fprintf(tw, "  %s\t%s\n", k, show(here, k))
		}
		tw.Flush()
		return
	}
	fmt.Fprintf(tw, "  \tHWNPUD\tTHIS SHELL\n")
	for _, k := range names {
		mark := ""
		if slices.Contains(differ, k) {
			mark = " *"
		}
		fmt.Fprintf(tw, "  %s%s\t%s\t%s\n", k, mark, show(there, k), show(here, k))
	}
	tw.Flush()
}
