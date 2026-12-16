//go:build windows

package daemon

import (
	"os"
	"syscall"

	"golang.org/x/sys/windows"
)

// engineAttr starts the engine in a process group of its own, so that a Ctrl-C at the terminal of
// a supervisor run by hand is the supervisor's to pass on, and so that CTRL_BREAK can be sent to
// the engine alone.
func engineAttr() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{CreationFlags: windows.CREATE_NEW_PROCESS_GROUP}
}

// askToEnd asks the engine to end with CTRL_BREAK (Go's os.Interrupt: it closes its models).
// Windows has no SIGTERM; without a console shared with the engine the event cannot be sent.
func askToEnd(p *os.Process) error {
	return windows.GenerateConsoleCtrlEvent(windows.CTRL_BREAK_EVENT, uint32(p.Pid))
}

// alive says whether the process pid runs.
func alive(pid int) bool {
	h, err := windows.OpenProcess(windows.SYNCHRONIZE, false, uint32(pid))
	if err != nil {
		return false // gone (or not ours to see)
	}
	defer windows.CloseHandle(h)
	ev, _ := windows.WaitForSingleObject(h, 0)
	return ev == uint32(windows.WAIT_TIMEOUT)
}
