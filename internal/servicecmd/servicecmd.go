// Package servicecmd is bonsaiai service: the commands that look after bonsaiaid (docs/design/bonsaiaid.md),
// the per-user process that owns the NPU and the models. bonsaiaid itself is what the service manager
// runs (serve, engine); the commands for the user are bonsaiai's.
//
//	bonsaiai service install    # a LaunchAgent (Mac), systemd user units (Linux): bonsaiaid starts at the first connection; the Run key (Windows): at login
//	bonsaiai service status     # whether it runs, its settings, what it holds
//	bonsaiai service start      # start it now: through the service, else in the background until stopped (--foreground: here)
//	bonsaiai service stop       # end it (a command that needs it starts it again)
//	bonsaiai service restart    # end it and start it again: a new executable, the settings as they are now
//	bonsaiai service uninstall
//
// Nothing of it is needed to use bonsaiaid: a command that finds none answering starts one in the
// background, which exits when it has been idle (daemon.Use, daemon.Launch). A bonsaiaid run in the
// foreground (start --foreground, bonsaiaid serve) is stopped and restarted from another terminal the
// same way: it runs itself again in its own process.
package servicecmd

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/daemon"
	"github.com/shibukawa/bonsaiai/internal/envfile"
)

// Cmd is bonsaiai service.
type Cmd struct {
	Status    StatusCmd    `cmd:"" default:"1" help:"Whether bonsaiaid is installed and runs, its settings, and what it holds (the command when none is named)."`
	Install   InstallCmd   `cmd:"" help:"Install bonsaiaid as a service: a LaunchAgent on the Mac and systemd user units on Linux, which start it when a client connects and end it when idle; on Windows the Run key, which starts it at login. Without it a command starts bonsaiaid when it needs it."`
	Uninstall UninstallCmd `cmd:"" help:"Stop bonsaiaid and remove the service."`
	Start     StartCmd     `cmd:"" help:"Start bonsaiaid and its engine now: through the service on the Mac and Linux, else in the background until bonsaiai service stop (--foreground: here, Ctrl-C ends it)."`
	Stop      StopCmd      `cmd:"" help:"End bonsaiaid and its engine (a command that needs it starts it again)."`
	Restart   RestartCmd   `cmd:"" help:"End bonsaiaid and its engine (the requests going on fail) and start them again, with the executable and the settings as they are now."`
}

// Bonsaiaid is bonsaiaid's executable: this one when it is bonsaiaid, else the bonsaiaid beside it, else the
// one on PATH.
func Bonsaiaid() (string, error) {
	exe, err := daemon.Executable()
	if err != nil {
		return "", fmt.Errorf("%w: go install ./cmd/bonsaiaid", err)
	}
	return exe, nil
}

// installed says whether the service listens on the client's socket: the installed service's,
// not another of BONSAIAI_DAEMON_SOCKET (a bonsaiaid of a worktree, run by hand beside it).
func installed(cl *daemon.Client) bool {
	return daemon.Installed() != "" && cl.Socket == daemon.DefaultSocketPath()
}

// activated says whether the installed service starts bonsaiaid when a client connects (launchd,
// systemd), not only at login (Windows's Run key).
func activated(cl *daemon.Client) bool {
	return installed(cl) && runtime.GOOS != "windows"
}

// InstallCmd installs the service.
type InstallCmd struct{}

func (c *InstallCmd) Run() error {
	exe, err := Bonsaiaid()
	if err != nil {
		return err
	}
	if err := daemon.Install(exe, os.Stdout); err != nil {
		return err
	}
	if unseen := shellOnly(); len(unseen) > 0 {
		fmt.Fprintf(os.Stderr, "bonsaiaid does not see what only the shell sets: %s. bonsaiai config sets them for bonsaiaid too.\n", strings.Join(unseen, ", "))
	}
	return nil
}

// shellOnly are bonsaiai's variables (and Hugging Face's and AWS's) the environment sets that no
// .env file does and the service manager does not give the service either (launchd gives none
// of them, systemd those of environment.d): the service does not get them.
func shellOnly() []string {
	fromFiles := map[string]bool{}
	for _, f := range envfile.Loaded {
		for _, name := range f.Set {
			fromFiles[name] = true
		}
	}
	service := map[string]bool{}
	for _, kv := range daemon.ServiceEnviron() {
		service[kv] = true
	}
	var out []string
	for _, kv := range os.Environ() {
		name, _, _ := strings.Cut(kv, "=")
		if fromFiles[name] || service[kv] || strings.HasPrefix(name, "BONSAIAI_DAEMON") {
			continue
		}
		for _, p := range envfile.Prefixes {
			if strings.HasPrefix(name, p) {
				if d := envfile.Display(name); !slices.Contains(out, d) {
					out = append(out, d)
				}
				break
			}
		}
	}
	sort.Strings(out)
	return out
}

// UninstallCmd removes the service.
type UninstallCmd struct{}

func (c *UninstallCmd) Run(ctx context.Context) error {
	daemon.NewClient(daemon.DefaultSocketPath()).Quit(ctx)
	return daemon.Uninstall(os.Stdout)
}

// StatusCmd shows the daemon.
type StatusCmd struct{}

func (c *StatusCmd) Run(ctx context.Context) error {
	cl := daemon.NewClient("")
	if exe := daemon.Installed(); exe != "" {
		fmt.Printf("installed: %s (%s)", exe, daemon.ServiceFile())
		if !installed(cl) {
			fmt.Printf(", on %s, not this socket", daemon.DefaultSocketPath())
		}
		fmt.Println()
	} else {
		fmt.Println("installed: no (a command starts bonsaiaid when it needs it; bonsaiai service install starts it with the system)")
	}
	st, err := cl.Status(ctx)
	if err != nil {
		fmt.Printf("running: no (%v)\n", err)
		return nil
	}
	how := "in the foreground"
	if st.Service != "" {
		how = "started by " + st.Service
	}
	if st.ExitIdle {
		how += ", exits when idle"
	}
	fmt.Printf("running: pid %d, %s, build %s, protocol %d, %s\n", st.PID, how, st.Build, st.Protocol, cl.Socket)
	if st.Web != "" {
		fmt.Printf("web page: %s (bonsaiai ui opens it)\n", st.Web)
	}
	if note := daemon.VersionNote(st.Hello); note != "" {
		fmt.Println("note: " + note)
	}
	printSettings(st.Hello)
	if st.Engine == 0 {
		fmt.Println("engine: not running (it starts at the next request)")
		return nil
	}
	fmt.Printf("engine: pid %d, idle %s", st.Engine, st.Idle)
	if st.NPUBytes > 0 {
		if runtime.GOOS == "darwin" {
			fmt.Printf(", the Neural Engine holds %.2f GiB", float64(st.NPUBytes)/(1<<30))
		} else {
			fmt.Printf(", its NPU buffers %.2f GiB (pinned)", float64(st.NPUBytes)/(1<<30))
		}
	}
	fmt.Println()
	for _, b := range st.Busy {
		fmt.Printf("  busy: %s (the next load waits for it)\n", b)
	}
	for _, m := range st.Held {
		fmt.Printf("  %s (%s): loaded once, for %d %s\n", m.Model, m.Role, m.Uses, map[bool]string{true: "client", false: "clients"}[m.Uses == 1])
	}
	for _, m := range st.Models {
		where := "all on the NPU"
		if !m.OnNPU {
			where = "NOT all on the NPU"
		}
		fmt.Printf("  %s: context %d tokens, %s (%s)\n", m.Name, m.Context, where, m.Device)
	}
	return nil
}

// printSettings shows bonsaiaid's settings by their keys, where they were read from, and what
// differs here.
func printSettings(h daemon.Hello) {
	files := "none"
	if len(h.Files) > 0 {
		files = strings.Join(h.Files, ", ")
	}
	fmt.Printf("settings: from %s and the environment bonsaiaid was started with (bonsaiai config changes them)\n", files)
	if h.SettingsError != "" {
		fmt.Printf("  error: %s\n", h.SettingsError)
	}
	for _, k := range envfile.Keys {
		items, set := k.Get(h.Settings)
		switch {
		case !set:
		case k.List():
			fmt.Printf("  %s = %s\n", k.Name, strings.Join(items, ", "))
		default:
			fmt.Printf("  %s = %s\n", k.Name, items[0])
		}
	}
	var other []string
	for name := range h.Settings {
		if _, ok := envfile.KeyOf(name); !ok {
			other = append(other, name)
		}
	}
	sort.Strings(other)
	for _, name := range other {
		fmt.Printf("  %s=%s\n", name, h.Settings[name])
	}
	if _, set := h.Settings["BONSAIAI_CACHE"]; !set {
		fmt.Println("  cache unset: the models are in bonsaiai in the user cache directory")
	}
	if _, set := h.Settings[envfile.PolicyEnv]; !set {
		fmt.Println("  model-allowlist and model-denylist unset: every model but those that may make NSFW pictures (and what models.yaml's policy: refuses)")
	}
	if len(h.Pending) > 0 {
		var shown []string
		for _, n := range h.Pending {
			if d := envfile.Display(n); !slices.Contains(shown, d) {
				shown = append(shown, d)
			}
		}
		fmt.Printf("  the engine still runs with the old %s: it is stopped when no request goes on, and starts again with these (bonsaiai service restart: now)\n", strings.Join(shown, ", "))
	}
	here := daemon.Settings(os.Environ())
	for _, m := range daemon.Compare(here, h.Settings) {
		fmt.Printf("  differs here: %s (bonsaiaid's is used)\n", m)
	}
	if v := here[envfile.PolicyEnv]; v != "" && v != h.Settings[envfile.PolicyEnv] {
		fmt.Printf("  here %s=%s: it narrows bonsaiaid's for the clients of this shell\n", envfile.PolicyEnv, v)
	}
}

// StartCmd starts the daemon: through the service when it starts at a connection, else in the
// background (or the foreground).
type StartCmd struct {
	Foreground bool `help:"Run bonsaiaid here, in the foreground, with its log here: Ctrl-C, or bonsaiai service stop in another terminal, ends it."`
}

func (c *StartCmd) Run(ctx context.Context) error {
	cl := daemon.NewClient("")
	_, err := cl.Hello(ctx)
	if errors.Is(err, daemon.ErrNotRunning) && c.Foreground {
		return foreground(cl.Socket)
	}
	if errors.Is(err, daemon.ErrNotRunning) && !activated(cl) {
		by := daemon.ByStart
		if installed(cl) {
			by = daemon.ByLogin // as at login
		}
		h, err := daemon.Launch(ctx, cl.Socket, daemon.LaunchOptions{By: by})
		if err != nil {
			return err
		}
		fmt.Printf("bonsaiaid runs in the background: pid %d, build %s, until bonsaiai service stop (log: %s)\n", h.PID, h.Build, daemon.OwnLogPath())
		return nil
	}
	if err != nil {
		return err
	}
	h, err := cl.Start(ctx)
	if err != nil {
		return err
	}
	fmt.Printf("bonsaiaid runs: pid %d, engine pid %d, build %s\n", h.PID, h.Engine, h.Build)
	return nil
}

// foreground runs bonsaiaid serve in this process, in place of this command: its log comes here, and
// Ctrl-C ends it. It gets the environment this command was started with, without what the .env
// files set, to read the files itself (and again when they change).
func foreground(socket string) error {
	exe, err := Bonsaiaid()
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "bonsaiaid does not answer on %s: running it here, in the foreground; Ctrl-C or bonsaiai service stop ends it\n", socket)
	return daemon.Exec(exe, []string{exe, "serve"}, envfile.Original())
}

// StopCmd ends the daemon.
type StopCmd struct{}

func (c *StopCmd) Run(ctx context.Context) error {
	cl := daemon.NewClient("")
	h, err := cl.Hello(ctx)
	if err != nil {
		return err
	}
	if err := cl.Quit(ctx); err != nil {
		return err
	}
	// its engine closes its models first (up to 30 seconds): its files are in use until then
	if !daemon.WaitExit(45*time.Second, h.Engine, h.PID) {
		return fmt.Errorf("bonsaiaid (pid %d, engine pid %d) was asked to stop and still runs (its log: %s)", h.PID, h.Engine, daemon.LogWhere())
	}
	switch h.Service {
	case "launchd", "systemd":
		fmt.Printf("bonsaiaid stopped (%s starts it again at the next connection; bonsaiai service uninstall keeps it stopped)\n", h.Service)
	default:
		fmt.Println("bonsaiaid stopped (a command that needs it starts it again)")
	}
	return nil
}

// RestartCmd ends the daemon and starts it again.
type RestartCmd struct{}

func (c *RestartCmd) Run(ctx context.Context) error {
	cl := daemon.NewClient("")
	if _, err := cl.Hello(ctx); errors.Is(err, daemon.ErrNotRunning) {
		return (&StartCmd{}).Run(ctx)
	}
	old, h, err := cl.Restart(ctx)
	if err != nil {
		return err
	}
	fmt.Printf("bonsaiaid restarted: pid %d, engine pid %d, build %s (was %s)\n", h.PID, h.Engine, h.Build, old.Build)
	return nil
}
