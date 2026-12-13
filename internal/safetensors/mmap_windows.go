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
// pages ahead in the background, as madvise(MADV_WILLNEED) on Unix: a byte of every page, so that
// each is in the process's view. A byte of every 64 KiB left most of them out, and each token's
// row of the tables was a page fault later, in the step (FrogNano-4B's 1.27 GB tables on a
// Snapdragon X2 Plus: about 1.5 ms a lookup, 4.7 s of 2 minutes of generation).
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
		for i := 0; i < len(b); i += 4 << 10 {
			sink += b[i]
		}
		_ = sink
		f.locked = lockPages(b)
	}()
	return nil
}

// lockPages keeps b's pages in the working set (VirtualLock, the working set's minimum grown by
// as much, as internal/llm/experts wires its experts): Windows trimmed the working set of a chat
// model's engine every few seconds (a Snapdragon X2 Plus of 32 GB: tens of thousands of page
// faults a second, the tables' rows a token read back each time). False when it cannot.
func lockPages(b []byte) bool {
	p := windows.CurrentProcess()
	var lo, hi uintptr
	var flags uint32
	windows.GetProcessWorkingSetSizeEx(p, &lo, &hi, &flags)
	n := uintptr(len(b))
	if windows.SetProcessWorkingSetSizeEx(p, lo+n, max(hi, lo+n+(64<<20)), windows.QUOTA_LIMITS_HARDWS_MIN_DISABLE|windows.QUOTA_LIMITS_HARDWS_MAX_DISABLE) != nil {
		return false
	}
	if windows.VirtualLock(uintptr(unsafe.Pointer(unsafe.SliceData(b))), n) != nil {
		windows.SetProcessWorkingSetSizeEx(p, lo, hi, flags)
		return false
	}
	return true
}

func unlockPages(b []byte) {
	n := uintptr(len(b))
	if windows.VirtualUnlock(uintptr(unsafe.Pointer(unsafe.SliceData(b))), n) != nil {
		return
	}
	p := windows.CurrentProcess()
	var lo, hi uintptr
	var flags uint32
	if windows.GetProcessWorkingSetSizeEx(p, &lo, &hi, &flags); lo > n {
		windows.SetProcessWorkingSetSizeEx(p, lo-n, hi, windows.QUOTA_LIMITS_HARDWS_MIN_DISABLE|windows.QUOTA_LIMITS_HARDWS_MAX_DISABLE)
	}
}

func (f *File) unmap() {
	f.prefetchWG.Wait()
	if f.locked {
		unlockPages(f.mapped)
		f.locked = false
	}
	if f.mapped != nil {
		windows.UnmapViewOfFile(uintptr(unsafe.Pointer(unsafe.SliceData(f.mapped))))
		f.mapped = nil
	}
}
