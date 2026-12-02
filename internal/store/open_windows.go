package store

import (
	"os"
	"syscall"
)

// openSource opens a file to put for reading, letting others delete and rename it meanwhile
// (FILE_SHARE_DELETE, which os.Open does not give on Windows): an early put (StartEarly) must not
// stop the conversion it reads from removing or writing again a file of it.
func openSource(name string) (*os.File, error) {
	p, err := syscall.UTF16PtrFromString(name)
	if err != nil {
		return nil, &os.PathError{Op: "open", Path: name, Err: err}
	}
	h, err := syscall.CreateFile(p, syscall.GENERIC_READ, syscall.FILE_SHARE_READ|syscall.FILE_SHARE_WRITE|syscall.FILE_SHARE_DELETE,
		nil, syscall.OPEN_EXISTING, syscall.FILE_ATTRIBUTE_NORMAL, 0)
	if err != nil {
		return nil, &os.PathError{Op: "open", Path: name, Err: err}
	}
	return os.NewFile(uintptr(h), name), nil
}
