//go:build windows

// Command bonsaiaidw runs the bonsaiaid.exe beside it without a console window, as pythonw does
// python. Built as a program for windows (go build -ldflags=-H=windowsgui; the release does), Windows
// gives it no console, and it starts bonsaiaid with none either: the Run key of bonsaiai service
// install runs "bonsaiaidw.exe start" at login, which would otherwise show a console for a moment.
//
// It ends with bonsaiaid's exit code. What bonsaiaid writes goes nowhere: bonsaiaid serve writes its
// own log (daemon.OwnLogPath).
package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"syscall"

	"golang.org/x/sys/windows"
)

func main() {
	self, err := os.Executable()
	if err != nil {
		os.Exit(125)
	}
	cmd := exec.Command(filepath.Join(filepath.Dir(self), "bonsaiaid.exe"), os.Args[1:]...)
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: windows.CREATE_NO_WINDOW}
	if err := cmd.Run(); err != nil && cmd.ProcessState == nil {
		os.Exit(127)
	}
	os.Exit(cmd.ProcessState.ExitCode())
}
