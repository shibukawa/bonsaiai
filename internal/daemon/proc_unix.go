//go:build unix

package daemon

import (
	"errors"
	"os"
	"syscall"
)

// engineAttr puts the engine in a process group of its own: a Ctrl-C at the terminal of a
// supervisor run by hand is the supervisor's to pass on.
func engineAttr() *syscall.SysProcAttr { return &syscall.SysProcAttr{Setpgid: true} }

// askToEnd asks the engine to end (SIGTERM: it closes its models).
func askToEnd(p *os.Process) error { return p.Signal(syscall.SIGTERM) }

// alive says whether the process pid runs (or is a zombie not yet waited for).
func alive(pid int) bool {
	return !errors.Is(syscall.Kill(pid, 0), syscall.ESRCH)
}
