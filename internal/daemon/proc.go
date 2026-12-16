package daemon

import (
	"os"
	"syscall"
	"time"
)

// ChildAttr is what a process that starts bonsaiaid and ends it (bonsaiai-dev daemon) starts it
// with so that AskToEnd reaches it: on Windows a process group of its own (CTRL_BREAK goes to a
// group), a group of its own on Unix too.
func ChildAttr() *syscall.SysProcAttr { return engineAttr() }

// AskToEnd asks a bonsaiaid started with ChildAttr to end, closing its models: SIGTERM, on
// Windows CTRL_BREAK (Go's os.Interrupt), which has no SIGTERM.
func AskToEnd(p *os.Process) error { return askToEnd(p) }

// WaitExit waits until the processes pids (0s left out) have exited, up to timeout: false when one
// still runs then. A bonsaiaid that was asked to quit has its files in use until it has (an
// installer that replaces them waits for it).
func WaitExit(timeout time.Duration, pids ...int) bool {
	deadline := time.Now().Add(timeout)
	for _, pid := range pids {
		if pid == 0 {
			continue
		}
		for alive(pid) {
			if time.Now().After(deadline) {
				return false
			}
			time.Sleep(100 * time.Millisecond)
		}
	}
	return true
}
