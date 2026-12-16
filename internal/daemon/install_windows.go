package daemon

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"golang.org/x/sys/windows/registry"
)

// On Windows the service is a value of the user's Run key, which starts "bonsaiaid start" at login:
// that starts the supervisor in the background (Launch, ByLogin) and ends. A service of Windows
// would run as another user, in a session of its own, without the user's files, cache and NPU
// session. Without it a client starts the supervisor when none answers (Use).

// runKey is the user's Run key, runValue bonsaiaid's value in it.
const (
	runKey   = `Software\Microsoft\Windows\CurrentVersion\Run`
	runValue = "bonsaiaid"
)

// ServiceFile is where the service is defined: the Run key's value.
func ServiceFile() string { return `HKCU\` + runKey + `\` + runValue }

// LogWhere is where bonsaiaid's log is.
func LogWhere() string { return OwnLogPath() }

// OwnLogPath is the log bonsaiaid writes: bonsaiaid.log beside its socket, in bonsaiai in the
// user's local application data.
func OwnLogPath() string {
	dir, err := os.UserCacheDir()
	if err != nil {
		dir = os.TempDir()
	}
	return filepath.Join(dir, "bonsaiai", "bonsaiaid.log")
}

// ServiceEnviron is what the service gets beyond the .env files: Windows gives a program of the
// Run key the user's environment, not a shell's.
func ServiceEnviron() []string { return nil }

// RunCommand is the Run key's command for exe: bonsaiaidw.exe beside it, which runs it without a
// console window, else exe itself, whose console shows for a moment (a bonsaiaid of go install
// without bonsaiaidw).
func RunCommand(exe string) string {
	if w := filepath.Join(filepath.Dir(exe), "bonsaiaidw.exe"); isFile(w) {
		return `"` + w + `" start`
	}
	return `"` + exe + `" start`
}

// Install puts bonsaiaid in the user's Run key, which starts it at login, and starts it now unless
// it runs. An installed one is replaced.
func Install(exe string, out io.Writer) error {
	if exe == "" {
		var err error
		if exe, err = Executable(); err != nil {
			return err
		}
	}
	exe, err := filepath.Abs(exe)
	if err != nil {
		return err
	}
	if strings.Contains(exe, string(filepath.Separator)+"go-build") {
		return fmt.Errorf("%s is a go run build, gone when it exits: go install ./cmd/bonsaiaid, then bonsaiai service install", exe)
	}
	k, _, err := registry.CreateKey(registry.CURRENT_USER, runKey, registry.SET_VALUE)
	if err != nil {
		return err
	}
	defer k.Close()
	cmd := RunCommand(exe)
	if err := k.SetStringValue(runValue, cmd); err != nil {
		return err
	}
	if !strings.Contains(cmd, "bonsaiaidw.exe") {
		fmt.Fprintf(out, "no bonsaiaidw.exe beside %s: its console shows for a moment at login (go build -ldflags=-H=windowsgui ./cmd/bonsaiaidw puts one there)\n", exe)
	}
	socket := DefaultSocketPath()
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Second)
	defer cancel()
	if _, err := NewClient(socket).Hello(ctx); errors.Is(err, ErrNotRunning) {
		if _, err := Launch(ctx, socket, LaunchOptions{By: ByLogin}); err != nil {
			return fmt.Errorf("installed, but it did not start: %w", err)
		}
	}
	fmt.Fprintf(out, "installed %s: Windows runs %s at login; it listens on %s (log: %s)\n", ServiceFile(), cmd, socket, OwnLogPath())
	return nil
}

// Uninstall removes bonsaiaid's value from the Run key. A bonsaiaid that runs is not stopped here
// (bonsaiai service uninstall stops it first).
func Uninstall(out io.Writer) error {
	k, err := registry.OpenKey(registry.CURRENT_USER, runKey, registry.SET_VALUE)
	if err != nil {
		fmt.Fprintf(out, "%s is not installed\n", ServiceFile())
		return nil
	}
	defer k.Close()
	if err := k.DeleteValue(runValue); err != nil {
		if errors.Is(err, registry.ErrNotExist) {
			fmt.Fprintf(out, "%s is not installed\n", ServiceFile())
			return nil
		}
		return err
	}
	fmt.Fprintf(out, "uninstalled %s\n", ServiceFile())
	return nil
}

// Installed is the bonsaiaid the Run key starts, "" when there is none.
func Installed() string {
	k, err := registry.OpenKey(registry.CURRENT_USER, runKey, registry.QUERY_VALUE)
	if err != nil {
		return ""
	}
	defer k.Close()
	v, _, err := k.GetStringValue(runValue)
	if err != nil {
		return ""
	}
	return runExecutable(v)
}

// runExecutable is the bonsaiaid of a Run key's command (RunCommand): the first argument, the
// bonsaiaid.exe beside it when it is bonsaiaidw.exe.
func runExecutable(cmd string) string {
	exe := cmd
	if strings.HasPrefix(cmd, `"`) {
		if i := strings.Index(cmd[1:], `"`); i >= 0 {
			exe = cmd[1 : i+1]
		}
	} else if i := strings.IndexByte(cmd, ' '); i >= 0 {
		exe = cmd[:i]
	}
	if strings.EqualFold(filepath.Base(exe), "bonsaiaidw.exe") {
		exe = filepath.Join(filepath.Dir(exe), "bonsaiaid.exe")
	}
	return exe
}
