//go:build !darwin && !linux && !windows

package daemon

import (
	"errors"
	"io"
	"os"
	"path/filepath"
)

var errService = errors.New("bonsaiai service install: only the Mac's LaunchAgent, systemd's user units and Windows's Run key; bonsaiai service start runs it until stopped")

// Install is the Mac's, Linux's and Windows's.
func Install(string, io.Writer) error { return errService }

// Uninstall is the Mac's and Linux's.
func Uninstall(io.Writer) error { return errService }

// Installed is the Mac's and Linux's.
func Installed() string { return "" }

// ServiceFile is the Mac's and Linux's.
func ServiceFile() string { return "" }

// LogWhere is where bonsaiaid's log is.
func LogWhere() string { return OwnLogPath() }

// OwnLogPath is the log of a bonsaiaid started in the background (Launch).
func OwnLogPath() string {
	dir, err := os.UserCacheDir()
	if err != nil {
		dir = os.TempDir()
	}
	return filepath.Join(dir, "bonsaiai", "bonsaiaid.log")
}

// ServiceEnviron is the Mac's and Linux's.
func ServiceEnviron() []string { return nil }
