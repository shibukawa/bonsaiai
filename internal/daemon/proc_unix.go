//go:build unix

package daemon

import (
	"os"
	"syscall"
)

// engineAttr puts the engine in a process group of its own: a Ctrl-C at the terminal of a
// supervisor run by hand is the supervisor's to pass on.
func engineAttr() *syscall.SysProcAttr { return &syscall.SysProcAttr{Setpgid: true} }

// askToEnd asks the engine to end (SIGTERM: it closes its models).
func askToEnd(p *os.Process) error { return p.Signal(syscall.SIGTERM) }
