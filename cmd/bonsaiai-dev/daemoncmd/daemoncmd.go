// Package daemoncmd is bonsaiai-dev daemon: a bonsaiaid built from this checkout, on a socket of its
// own, beside the installed one. The commands are clients of bonsaiaid (docs/design/bonsaiaid.md,
// "Clients without the engine"), so a worktree's code is tried through its own bonsaiaid.
package daemoncmd

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/shibukawa/bonsaiai/internal/daemon"
)

// Cmd is bonsaiai-dev daemon.
type Cmd struct {
	Socket  string        `placeholder:"PATH" help:"The socket to serve on (default: bonsaiaid.sock in a new folder of the user's cache)."`
	Idle    time.Duration `default:"10m" help:"How long the engine keeps its models without a request."`
	Command []string      `arg:"" optional:"" passthrough:"" help:"A command to run with BONSAIAI_DAEMON_SOCKET set to the socket (after --); the bonsaiaid stops when it ends. Without one, it serves until interrupted and prints the variable to set."`
	Offline bool          `help:"Check that the command runs without the network, as a prepared model does: bonsaiaid's source and its proxy are a recorder here (no source written back to, so a reader), every request it gets is listed when the command ends, and any is an error."`
}

// Run builds ./cmd/bonsaiaid of the module here, serves on the socket and runs the command.
func (c *Cmd) Run() error {
	ctx := context.Background()
	if len(c.Command) > 0 && c.Command[0] == "--" {
		c.Command = c.Command[1:]
	}
	root, err := moduleRoot()
	if err != nil {
		return err
	}
	dir, err := os.MkdirTemp(cacheDir(), "bonsaiaid-dev-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	bin := filepath.Join(dir, "bonsaiaid")
	if runtime.GOOS == "windows" {
		bin += ".exe" // exec runs no file without its extension there
	}
	build := exec.CommandContext(ctx, "go", "build", "-o", bin, "./cmd/bonsaiaid")
	build.Dir, build.Stdout, build.Stderr = root, os.Stderr, os.Stderr
	if err := build.Run(); err != nil {
		return fmt.Errorf("bonsaiai-dev daemon: building bonsaiaid: %w", err)
	}
	sock := c.Socket
	if sock == "" {
		sock = filepath.Join(dir, "bonsaiaid.sock")
	}
	env := os.Environ()
	var rec *recorder
	if c.Offline {
		if rec, err = startRecorder(); err != nil {
			return err
		}
		defer rec.close()
		env = rec.environ(env)
	}
	srv := exec.Command(bin, "serve", "--socket", sock, "--idle", c.Idle.String())
	srv.Env = append(env, daemon.SocketEnv+"="+sock)
	srv.Stdout, srv.Stderr = os.Stderr, os.Stderr
	if runtime.GOOS == "windows" {
		// a group of its own, which CTRL_BREAK reaches (Windows has no SIGTERM: a signal sent
		// there does nothing, and the wait below never ended)
		srv.SysProcAttr = daemon.ChildAttr()
	}
	if err := srv.Start(); err != nil {
		return err
	}
	defer func() {
		ended := make(chan struct{})
		go func() { srv.Wait(); close(ended) }()
		if err := daemon.AskToEnd(srv.Process); err != nil {
			srv.Process.Kill()
		}
		select {
		case <-ended:
		case <-time.After(30 * time.Second): // its models not closed by then
			srv.Process.Kill()
			<-ended
		}
	}()
	if err := waitFor(ctx, sock); err != nil {
		return err
	}
	if len(c.Command) == 0 {
		fmt.Fprintf(os.Stderr, "bonsaiaid of %s serves on %s: in another shell,\n  export %s=%s\nInterrupt (Ctrl-C) to stop it.\n", root, sock, daemon.SocketEnv, sock)
		sig := make(chan os.Signal, 1)
		signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
		<-sig
		return nil
	}
	cmd := exec.CommandContext(ctx, c.Command[0], c.Command[1:]...)
	cmd.Env = append(env, daemon.SocketEnv+"="+sock, daemon.ModeEnv+"=on")
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	err = cmd.Run()
	if rec != nil {
		if got := rec.requests(); len(got) > 0 {
			fmt.Fprintf(os.Stderr, "bonsaiai-dev daemon --offline: %d requests to the network:\n", len(got))
			for _, r := range got {
				fmt.Fprintf(os.Stderr, "  %s\n", r)
			}
			return errors.Join(err, fmt.Errorf("bonsaiai-dev daemon --offline: the command reached the network %d times", len(got)))
		}
		fmt.Fprintln(os.Stderr, "bonsaiai-dev daemon --offline: no request to the network")
	}
	return err
}

// moduleRoot is the folder of the go.mod of bonsaiai here (go env GOMOD).
func moduleRoot() (string, error) {
	out, err := exec.Command("go", "env", "GOMOD").Output()
	mod := strings.TrimSpace(string(out))
	if err != nil || mod == "" || mod == os.DevNull {
		return "", errors.New("bonsaiai-dev daemon: run it in a checkout of bonsaiai (go env GOMOD names none)")
	}
	return filepath.Dir(mod), nil
}

// cacheDir is the user's cache folder: a socket's path must be short (104 bytes on a Mac).
func cacheDir() string {
	if d, err := os.UserCacheDir(); err == nil {
		return d
	}
	return os.TempDir()
}

// waitFor waits for bonsaiaid to answer on sock.
func waitFor(ctx context.Context, sock string) error {
	c := daemon.NewClient(sock)
	for range 100 {
		hctx, cancel := context.WithTimeout(ctx, time.Second)
		_, err := c.Hello(hctx)
		cancel()
		if err == nil {
			return nil
		}
		time.Sleep(100 * time.Millisecond)
	}
	return fmt.Errorf("bonsaiai-dev daemon: bonsaiaid does not answer on %s", sock)
}
