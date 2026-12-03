//go:build windows

package safetensors

import (
	"fmt"
	"unsafe"

	"golang.org/x/sys/windows"
)

// MapFile maps the whole file read-only (a view of a file mapping), as mmap does on Unix: the
// tensors Map gives are the system's pages of the file, not copies in the Go heap. LFM2-8B-A1B's
// experts (4.1 GB, read for the CPU) held in the heap had the collector let the process grow to
// twice that while it read a long prompt (16 GB private, 20.5 GB at its peak).
func (f *File) MapFile() error {
	if f.mapped != nil {
		return nil
	}
	fi, err := f.f.Stat()
	if err != nil {
		return err
	}
	size := fi.Size()
	if size == 0 {
		return nil
	}
	h, err := windows.CreateFileMapping(windows.Handle(f.f.Fd()), nil, windows.PAGE_READONLY, uint32(size>>32), uint32(size), nil)
	if err != nil {
		return fmt.Errorf("safetensors: mapping %s: %w", f.f.Name(), err)
	}
	// the view keeps the mapping: its handle is not needed past this
	defer windows.CloseHandle(h)
	addr, err := windows.MapViewOfFile(h, windows.FILE_MAP_READ, 0, 0, uintptr(size))
	if err != nil {
		return fmt.Errorf("safetensors: mapping %s: %w", f.f.Name(), err)
	}
	// the view's address as a slice, without converting a uintptr to a pointer (go vet's unsafeptr)
	var b []byte
	sh := (*struct {
		data     uintptr
		len, cap int
	})(unsafe.Pointer(&b))
	sh.data, sh.len, sh.cap = addr, int(size), int(size)
	f.mapped = b
	return nil
}

// PrefetchAsync maps the file read-only, and when its size is at most maxWillNeed bytes reads its
// pages ahead in the background (PrefetchVirtualMemory), as madvise(MADV_WILLNEED) on Unix.
func (f *File) PrefetchAsync(maxWillNeed int64) error {
	if err := f.MapFile(); err != nil {
		return err
	}
	if maxWillNeed <= 0 || len(f.mapped) == 0 || int64(len(f.mapped)) > maxWillNeed {
		return nil
	}
	b := f.mapped
	f.prefetchWG.Add(1)
	go func() {
		defer f.prefetchWG.Done()
		var sink byte
		for i := 0; i < len(b); i += 64 << 10 {
			sink += b[i]
		}
		_ = sink
	}()
	return nil
}

func (f *File) unmap() {
	f.prefetchWG.Wait()
	if f.mapped != nil {
		windows.UnmapViewOfFile(uintptr(unsafe.Pointer(unsafe.SliceData(f.mapped))))
		f.mapped = nil
	}
}
