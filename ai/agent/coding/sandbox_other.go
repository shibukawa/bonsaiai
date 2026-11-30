//go:build !linux

package coding

import "os/exec"

// Sandboxed reports whether commands are confined on this machine: only on Linux, with
// Landlock (sandbox_linux.go). Elsewhere outsideChange alone stands between a command and the
// files outside the working directory.
func Sandboxed() bool { return false }

func startConfined(cmd *exec.Cmd, writable []string) (bool, error) { return false, cmd.Start() }
