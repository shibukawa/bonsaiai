//go:build windows

package daemon

import (
	"os"
	"os/exec"
	"syscall"

	"golang.org/x/sys/windows"
)

// startDetached starts cmd without a console window and in a process group of its own: closing
// the terminal or a Ctrl-C there does not reach it. It gets a console of its own, without a
// window, which the engine it starts shares (CTRL_BREAK ends the engine: askToEnd). It is taken out
// of this process's job when the job lets it, so that a job ended with its processes (a terminal's,
// an IDE's) leaves it running.
func startDetached(cmd *exec.Cmd) (*exec.Cmd, error) {
	flags := uint32(windows.CREATE_NEW_PROCESS_GROUP | windows.CREATE_NO_WINDOW)
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: flags | windows.CREATE_BREAKAWAY_FROM_JOB}
	if err := cmd.Start(); err == nil {
		return cmd, nil
	}
	// a job that does not let its processes out: Access is denied
	again := exec.Command(cmd.Path, cmd.Args[1:]...)
	again.Env, again.Dir = cmd.Env, cmd.Dir
	again.SysProcAttr = &syscall.SysProcAttr{CreationFlags: flags}
	return again, again.Start()
}

// Exec runs exe with args (args[0] its name) and env in this process's place as Windows can: as a
// child with this process's standard input and output, whose exit code this process ends with.
func Exec(exe string, args, env []string) error {
	cmd := exec.Command(exe, args[1:]...)
	cmd.Env = env
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	err := cmd.Run()
	if cmd.ProcessState == nil {
		return err
	}
	os.Exit(cmd.ProcessState.ExitCode())
	return nil
}
