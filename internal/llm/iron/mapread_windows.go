//go:build windows

package iron

import (
	"os"
	"sync"
	"syscall"
	"unsafe"
)

// views are the mapping handles of the mapped files, by their first byte.
var views sync.Map

// mapRead maps size bytes of f read-only (the experts' file).
func mapRead(f *os.File, size int) ([]byte, error) {
	n := max(size, 1)
	h, err := syscall.CreateFileMapping(syscall.Handle(f.Fd()), nil, syscall.PAGE_READONLY, uint32(uint64(n)>>32), uint32(n), nil)
	if err != nil {
		return nil, os.NewSyscallError("CreateFileMapping", err)
	}
	addr, err := syscall.MapViewOfFile(h, syscall.FILE_MAP_READ, 0, 0, uintptr(n))
	if err != nil {
		syscall.CloseHandle(h)
		return nil, os.NewSyscallError("MapViewOfFile", err)
	}
	// the view is outside Go's heap; the copy through a pointer keeps vet's unsafeptr check quiet
	b := unsafe.Slice((*byte)(*(*unsafe.Pointer)(unsafe.Pointer(&addr))), n)
	views.Store(addr, h)
	return b[:size], nil
}

func unmapRead(b []byte) error {
	addr := uintptr(unsafe.Pointer(unsafe.SliceData(b[:cap(b)])))
	err := syscall.UnmapViewOfFile(addr)
	if h, ok := views.LoadAndDelete(addr); ok {
		syscall.CloseHandle(h.(syscall.Handle))
	}
	return err
}
