//go:build unix

package daemon

import (
	"os/exec"
	"syscall"
)

// startDetached starts cmd in a session of its own, without the terminal: closing the terminal
// (SIGHUP) or a Ctrl-C there does not reach it.
func startDetached(cmd *exec.Cmd) (*exec.Cmd, error) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	return cmd, cmd.Start()
}

// Exec runs exe with args (args[0] its name) and env in place of this process.
func Exec(exe string, args, env []string) error {
	return syscall.Exec(exe, args, env)
}
