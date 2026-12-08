package store

import (
	"errors"
	"os"
	"runtime"
	"syscall"
	"time"
)

// replace renames old to new over what new is, as os.Rename. On Windows a file another handle
// holds open (a reader of the same job or object, another process's) cannot be replaced or read
// for that moment (Access is denied, a sharing violation): it is tried again for a while, as
// readers hold files briefly. old is removed when it still fails.
func replace(old, new string) error {
	err := whileHeld(func() error { return os.Rename(old, new) })
	if err != nil {
		os.Remove(old)
	}
	return err
}

// readFile is os.ReadFile, tried again for a while on Windows while another handle holds the file
// (replace).
func readFile(name string) ([]byte, error) {
	var b []byte
	err := whileHeld(func() error {
		var err error
		b, err = os.ReadFile(name)
		return err
	})
	return b, err
}

// whileHeld runs f until it does not fail for a file held open (heldOpen), for a second at most.
func whileHeld(f func() error) error {
	err := f()
	for wait := time.Millisecond; err != nil && heldOpen(err) && wait < time.Second; wait *= 2 {
		time.Sleep(wait)
		err = f()
	}
	return err
}

// heldOpen is whether err is of a file another handle holds on Windows.
func heldOpen(err error) bool {
	if runtime.GOOS != "windows" {
		return false
	}
	var errno syscall.Errno
	if !errors.As(err, &errno) {
		return false
	}
	switch errno {
	case 5, 32, 33: // ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION
		return true
	}
	return false
}
