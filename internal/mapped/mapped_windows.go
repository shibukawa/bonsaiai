//go:build windows

package mapped

import (
	"fmt"
	"os"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Open reads the file at path. Not mapped on Windows: a mapped file cannot be written, replaced
// or removed until its view is closed, and the tables' files (the tokenizer's, closed by the
// collector) are rewritten while loaded. View maps one.
func Open(path string) (*File, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return &File{b: b}, nil
}

// View maps the file at path (a view of a file mapping, read only), for a caller that closes it
// soon. The Hexagon NPU's compiled contexts were read into Go's heap to be loaded: gpt-oss-20b's
// 78 of 4.5 GB left 2.2 GB of the process's private memory after they were loaded and closed,
// until the heap was given back.
func View(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close() // the view outlives the handles
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	size := fi.Size()
	if size == 0 {
		return &File{b: []byte{}}, nil
	}
	if int64(int(size)) != size {
		return nil, fmt.Errorf("mapped: %s is too large to map", path)
	}
	h, err := windows.CreateFileMapping(windows.Handle(f.Fd()), nil, windows.PAGE_READONLY, uint32(size>>32), uint32(size), nil)
	if err != nil {
		return nil, fmt.Errorf("mapped: mapping %s: %w", path, err)
	}
	defer windows.CloseHandle(h)
	addr, err := windows.MapViewOfFile(h, windows.FILE_MAP_READ, 0, 0, uintptr(size))
	if err != nil {
		return nil, fmt.Errorf("mapped: mapping %s: %w", path, err)
	}
	return &File{b: view(addr, int(size)), mapped: true}, nil
}

// Anon is n bytes of memory of their own, outside Go's heap, to be written (VirtualAlloc): Close
// gives them back to the system at once.
func Anon(n int) (*File, error) {
	if n == 0 {
		return &File{b: []byte{}}, nil
	}
	addr, err := windows.VirtualAlloc(0, uintptr(n), windows.MEM_COMMIT|windows.MEM_RESERVE, windows.PAGE_READWRITE)
	if err != nil {
		return nil, fmt.Errorf("mapped: %d bytes: %w", n, err)
	}
	return &File{b: view(addr, n), mapped: true, anon: true}, nil
}

// view is n bytes at addr as a slice, without converting a uintptr to a pointer (go vet's
// unsafeptr).
func view(addr uintptr, n int) []byte {
	var b []byte
	sh := (*struct {
		data     uintptr
		len, cap int
	})(unsafe.Pointer(&b))
	sh.data, sh.len, sh.cap = addr, n, n
	return b
}

func unmap(b []byte, anon bool) error {
	addr := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	if anon {
		return windows.VirtualFree(addr, 0, windows.MEM_RELEASE)
	}
	return windows.UnmapViewOfFile(addr)
}
