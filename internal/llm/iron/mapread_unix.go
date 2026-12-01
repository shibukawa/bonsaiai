//go:build unix

package iron

import (
	"os"
	"syscall"
)

// mapRead maps size bytes of f read-only (the experts' file).
func mapRead(f *os.File, size int) ([]byte, error) {
	return syscall.Mmap(int(f.Fd()), 0, size, syscall.PROT_READ, syscall.MAP_SHARED)
}

func unmapRead(b []byte) error { return syscall.Munmap(b) }
