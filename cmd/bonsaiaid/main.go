// bonsaiaid is the per-user process that owns the NPU and the models (docs/design/bonsaiaid.md):
// bonsaiai-chat, bonsaiai's commands and the apps of the ai package reach it over a Unix domain socket
// instead of running the Neural Engine in their own processes (BONSAIAI_DAEMON is on unless set
// off), so that one Core AI cache (under the name bonsaiaid) and one copy of a model on the Neural
// Engine serve them all.
//
// A client that finds none answering starts it in the background (daemon.Launch: bonsaiaid serve
// --exit-idle), and it exits when it has been idle. It is also what the service manager (launchd,
// systemd) runs, and Windows at login (the Run key: bonsaiaid start, through bonsaiaidw); it is
// looked after with bonsaiai service (internal/servicecmd):
//
//	go install ./cmd/bonsaiai ./cmd/bonsaiaid
//	bonsaiai service install    # a LaunchAgent (Mac), systemd user units (Linux), the Run key (Windows)
//	bonsaiai service status     # what it holds
//	bonsaiai service restart    # a new executable, the settings as they are now
//	bonsaiai service start      # not running: start it in the background, until stopped (--foreground: here)
//	bonsaiai ui                 # its web page: the models, their downloads, what it holds
//
// The supervisor (serve) holds the socket and starts the engine (the same executable with
// "engine"), which loads and runs the models and exits after BONSAIAI_DAEMON_IDLE (5m) without a
// request, giving the NPU's memory and its lock back; the supervisor exits after that too when
// launchd or systemd started it, and when its executable has been replaced (go install).
//
// The service starts without the shell's variables: bonsaiai's settings (model-source and the like)
// are kept in ~/.config/bonsaiai/.env, which bonsaiai config writes and bonsaiaid reads. On Linux,
// systemd's user manager also gives it ~/.config/environment.d's. A change of the files is
// applied without a restart: the supervisor reads them every few seconds and stops the engine
// when it has no request, and the next request starts one with them.
package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"runtime/pprof"
	"strings"
	"syscall"
	"time"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/aihost"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/daemon"
	"github.com/shibukawa/bonsaiai/internal/daemon/engine"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/envfile"
	"github.com/shibukawa/bonsaiai/internal/webui"
)

type cli struct {
	Serve  ServeCmd  `cmd:"" default:"1" help:"Run the supervisor: listen on the socket (or take launchd's or systemd's) and start the engine for the requests (the command when none is named). bonsaiai service looks after it."`
	Start  StartCmd  `cmd:"" help:"Start the supervisor in the background unless one answers, and end (what Windows runs at login: bonsaiai service install)."`
	Engine EngineCmd `cmd:"" hidden:"" help:"Run the engine (the supervisor starts it)."`
}

func main() {
	// Ctrl-C, launchd's bootout, systemd's stop and the supervisor's stop: the engine closes its models and
	// removes its socket, the supervisor stops the engine first
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	var c cli
	k := kong.Parse(&c,
		kong.Name("bonsaiaid"),
		kong.Description("The per-user process that owns the NPU and the models, for bonsaiai-chat and the apps (docs/design/bonsaiaid.md); bonsaiai service installs, starts, stops and shows it."),
		kong.UsageOnError(),
		kong.BindTo(ctx, (*context.Context)(nil)))
	k.FatalIfErrorf(k.Run())
}

// ServeCmd runs the supervisor.
type ServeCmd struct {
	Socket    string         `placeholder:"PATH" help:"The socket to listen on when the service manager did not start it with one (default: BONSAIAI_DAEMON_SOCKET, else bonsaiaid.sock in XDG_RUNTIME_DIR on Linux, in the user cache directory on the Mac and Windows)."`
	Idle      *time.Duration `help:"How long the engine keeps the models without a request (0: always) (default: BONSAIAI_DAEMON_IDLE, else 5m)."`
	Log       string         `placeholder:"FILE" help:"Append the log to FILE, not the standard error (a supervisor started in the background)."`
	StartedBy string         `hidden:"" help:"Who started it in the background (daemon.Launch)."`
	ExitIdle  bool           `hidden:"" help:"Exit after the idle time without a request, as under a service manager."`
	Web       *string        `placeholder:"ADDR" help:"Serve the web page on ADDR, a loopback address (off: none) (default: BONSAIAI_DAEMON_WEB, else 127.0.0.1:8424); bonsaiai ui opens it."`
}

func (c *ServeCmd) Run(ctx context.Context) error {
	s := &daemon.Supervisor{Socket: c.Socket, Idle: idle(c.Idle), StartedBy: c.StartedBy, ExitIdle: c.ExitIdle,
		Web: webui.Handler, WebAddr: daemon.WebAddr()}
	if c.Web != nil {
		s.WebAddr = *c.Web
		if strings.EqualFold(s.WebAddr, "off") {
			s.WebAddr = ""
		}
	}
	if c.Log != "" {
		f, err := daemon.OpenOwnLog(c.Log)
		if err != nil {
			return err
		}
		defer f.Close()
		fmt.Fprintf(f, "\n%s: bonsaiaid serve started\n", time.Now().Format(time.DateTime))
		s.Log = f
	}
	err := s.Run(ctx)
	if errors.Is(err, daemon.ErrRestart) {
		// bonsaiai service restart of a supervisor run by hand: the executable as it is now (go
		// install), in this process (the terminal it runs in), reading the .env files again
		exe, xerr := os.Executable()
		if xerr != nil {
			return xerr
		}
		return daemon.Exec(exe, os.Args, envfile.Original())
	}
	if err != nil && c.Log != "" {
		// started in the background, its standard error goes nowhere: another that started at
		// the same time and holds the socket, a socket it cannot make
		fmt.Fprintf(s.Log, "bonsaiaid serve: %v\n", err)
	}
	return err
}

// StartCmd starts the supervisor in the background.
type StartCmd struct{}

func (c *StartCmd) Run(ctx context.Context) error {
	cl := daemon.NewClient("")
	if _, err := cl.Hello(ctx); !errors.Is(err, daemon.ErrNotRunning) {
		return err
	}
	_, err := daemon.Launch(ctx, cl.Socket, daemon.LaunchOptions{By: daemon.ByLogin})
	return err
}

// EngineCmd runs the engine.
type EngineCmd struct {
	Socket string         `required:"" placeholder:"PATH" help:"The engine's socket."`
	Idle   *time.Duration `help:"How long it keeps the models without a request before it exits (0: always)."`
}

func (c *EngineCmd) Run(ctx context.Context) error {
	// the engine runs the models itself: its apps' (internal/aihost) are not sent on to bonsaiaid
	os.Setenv(daemon.ModeEnv, "off")
	profileEngine()
	e := &engine.Engine{Idle: idle(c.Idle), Log: os.Stderr, Held: aihost.Held, Busy: aihost.Busy}
	o := aihost.Options{Log: os.Stderr, Held: e.HeldDirs}
	e.AI = o.Handler()
	// what the cache keeps of the engine's are the models it holds loaded, not all it ever used
	cache.SetInUse(o.UnitInUse)
	err := e.Run(ctx, c.Socket)
	// the models kept after their last client (ai.Linger) closed too: the Hexagon NPU's driver
	// (HtpUsrDrv.dll) crashed in the process's exit with their graphs and shared memory still
	// open (0xc0000005, the engine left behind after each run on a Snapdragon X2 Plus)
	ai.EvictLingering()
	return err
}

func idle(d *time.Duration) time.Duration {
	if d != nil {
		return *d
	}
	return daemon.Idle()
}

// profileEngine writes a CPU profile of the engine's first seconds when BONSAIAI_DEV=engine.pprof=FILE
// says (engine.pprof.seconds, 60): a fixed time, since the engine may not end cleanly.
func profileEngine() {
	path := devenv.Value("engine.pprof")
	if path == "" {
		return
	}
	f, err := os.Create(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "bonsaiaid engine: %v\n", err)
		return
	}
	if err := pprof.StartCPUProfile(f); err != nil {
		fmt.Fprintf(os.Stderr, "bonsaiaid engine: %v\n", err)
		f.Close()
		return
	}
	time.AfterFunc(time.Duration(devenv.Int("engine.pprof.seconds", 60))*time.Second, func() {
		pprof.StopCPUProfile()
		f.Close()
		fmt.Fprintf(os.Stderr, "bonsaiaid engine: CPU profile written to %s\n", path)
	})
}
