package daemon

import (
	"os"
	"syscall"
)

// ChildAttr is what a process that starts bonsaiaid and ends it (bonsaiai-dev daemon) starts it
// with so that AskToEnd reaches it: on Windows a process group of its own (CTRL_BREAK goes to a
// group), a group of its own on Unix too.
func ChildAttr() *syscall.SysProcAttr { return engineAttr() }

// AskToEnd asks a bonsaiaid started with ChildAttr to end, closing its models: SIGTERM, on
// Windows CTRL_BREAK (Go's os.Interrupt), which has no SIGTERM.
func AskToEnd(p *os.Process) error { return askToEnd(p) }
