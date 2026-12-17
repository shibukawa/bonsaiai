package daemon

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/envfile"
)

// Who started a supervisor that no service manager did (Hello.Service), as Launch and the Run
// key of Windows say it with serve's --started-by.
const (
	// ByClient is a supervisor a client started because none answered (Use): it exits after
	// the idle time, and the next client starts another.
	ByClient = "a client, on demand"
	// ByStart is one bonsaiai service start started in the background: it stays until stopped.
	ByStart = "bonsaiai service start"
	// ByLogin is the one Windows starts at login (bonsaiai service install: the Run key).
	ByLogin = "the Run key, at login"
)

// LaunchOptions say how Launch starts bonsaiaid.
type LaunchOptions struct {
	// By is who started it (ByClient, ByStart, ByLogin), what its Hello says.
	By string
	// ExitIdle has it exit after the idle time without a request or an engine (ByClient).
	ExitIdle bool
}

// launchable says whether Use starts a bonsaiaid that does not answer: not in a test, which
// must not leave a bonsaiaid of the machine running.
var launchable = func() bool { return !testing.Testing() }

// Executable is bonsaiaid's executable: this one when it is bonsaiaid, else the bonsaiaid beside it
// (links followed: the commands of a package manager's links are beside theirs), else the one on
// PATH; Homebrew's as its opt link (Stable).
func Executable() (string, error) {
	self, err := os.Executable()
	if err != nil {
		return "", err
	}
	if real, err := filepath.EvalSymlinks(self); err == nil {
		self = real
	}
	name := "bonsaiaid"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	if strings.EqualFold(filepath.Base(self), name) {
		return Stable(self), nil
	}
	if p := filepath.Join(filepath.Dir(self), name); isFile(p) {
		return Stable(p), nil
	}
	if p, err := exec.LookPath("bonsaiaid"); err == nil {
		return filepath.Abs(p)
	}
	return "", errors.New("no bonsaiaid beside " + self + " or on PATH")
}

func isFile(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.Mode().IsRegular()
}

// Launch starts bonsaiaid serve on socket in the background, detached from this process and its
// terminal, with its log in OwnLogPath, and waits until it answers. Another started at the same
// time is as good: the one that answers is returned. It gets this process's environment without
// what the .env files set, which it reads itself (and again when they change), as a supervisor
// run by hand does.
func Launch(ctx context.Context, socket string, o LaunchOptions) (Hello, error) {
	exe, err := Executable()
	if err != nil {
		return Hello{}, err
	}
	logPath := OwnLogPath()
	args := []string{"serve", "--log", logPath}
	if socket != "" && socket != DefaultSocketPath() {
		args = append(args, "--socket", socket)
	}
	if o.By != "" {
		args = append(args, "--started-by", o.By)
	}
	if o.ExitIdle {
		args = append(args, "--exit-idle")
	}
	cmd := exec.Command(exe, args...)
	cmd.Env = envfile.Original()
	cmd, err = startDetached(cmd)
	if err != nil {
		return Hello{}, fmt.Errorf("starting %s: %w", exe, err)
	}
	exited := make(chan struct{})
	go func() { cmd.Wait(); close(exited) }()
	c := NewClient(socket)
	deadline := time.After(30 * time.Second)
	for {
		hctx, cancel := context.WithTimeout(ctx, 2*time.Second)
		h, err := c.Hello(hctx)
		cancel()
		if err == nil {
			return h, nil
		}
		select {
		case <-exited:
			// another one started at the same time holds the socket
			if h, err := c.Hello(ctx); err == nil {
				return h, nil
			}
			return Hello{}, fmt.Errorf("%s serve ended as it started (its log: %s)", exe, logPath)
		case <-deadline:
			return Hello{}, fmt.Errorf("%s serve does not answer on %s (its log: %s)", exe, c.Socket, logPath)
		case <-ctx.Done():
			return Hello{}, ctx.Err()
		case <-time.After(50 * time.Millisecond):
		}
	}
}

// ownLogLimit is the size of OwnLogPath past which OpenOwnLog starts it again (the one before
// kept as .old).
const ownLogLimit = 8 << 20

// OpenOwnLog opens path to append the log of a supervisor that no service manager logs for, and
// starts it anew, the old one kept beside as .old, when it has grown past a few MB.
func OpenOwnLog(path string) (*os.File, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	if fi, err := os.Stat(path); err == nil && fi.Size() > ownLogLimit {
		os.Remove(path + ".old")
		os.Rename(path, path+".old")
	}
	return os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
}

// startedBackground says whether a supervisor started with by was started in the background,
// by no service manager: a restart, or its executable replaced, ends it, and a client starts the
// next.
func startedBackground(by string) bool {
	return by == ByClient || by == ByStart || by == ByLogin
}

// Stable is exe as a path that outlives an upgrade: Homebrew's opt/NAME link for one in its
// Cellar/NAME/VERSION (the folder an upgrade removes), else exe. A LaunchAgent, a systemd unit and
// a supervisor's check that its executable was replaced need the path the next version is at.
func Stable(exe string) string {
	sep := string(filepath.Separator)
	i := strings.LastIndex(exe, sep+"Cellar"+sep)
	if i < 0 {
		return exe
	}
	parts := strings.SplitN(exe[i+len(sep+"Cellar"+sep):], sep, 3) // NAME, VERSION, the rest
	if len(parts) < 3 {
		return exe
	}
	opt := filepath.Join(exe[:i], "opt", parts[0], parts[2])
	a, err := os.Stat(opt)
	if err != nil {
		return exe
	}
	if b, err := os.Stat(exe); err != nil || !os.SameFile(a, b) {
		return exe
	}
	return opt
}
