//go:build darwin

package experts

import (
	"os"
	"syscall"
)

// openNoCache opens path with F_NOCACHE so cold expert reads bypass the OS page cache
// and avoid evicting hot experts on memory-constrained hosts.
func openNoCache(path string) (*os.File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	if _, _, errno := syscall.Syscall(syscall.SYS_FCNTL, f.Fd(), syscall.F_NOCACHE, 1); errno != 0 {
		_ = f.Close()
		return nil, errno
	}
	return f, nil
}
