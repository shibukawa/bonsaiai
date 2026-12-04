//go:build windows

package experts

import (
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

// The experts wired on Windows: VirtualLock keeps pages in the process's working set, which may
// hold no more than its minimum, so the minimum grows by what is locked first. Unwired, gpt-oss-20b's
// experts (10.2 GB, mapped) left the working set at 2.3 GB on a Snapdragon X2 Plus of 32 GB and a
// layer's experts took 2.0 ms a token (p99 10 ms) against 0.7 read from the heap.
var (
	wireMu sync.Mutex
	wired  uintptr // the bytes VirtualLock holds now, added to the working set's minimum
	base   struct{ min, max uintptr }
)

func mlock(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	wireMu.Lock()
	defer wireMu.Unlock()
	p := windows.CurrentProcess()
	if wired == 0 {
		var flags uint32
		windows.GetProcessWorkingSetSizeEx(p, &base.min, &base.max, &flags)
	}
	n := uintptr(len(b))
	if err := setWorkingSet(p, wired+n); err != nil {
		return err
	}
	if err := windows.VirtualLock(uintptr(unsafe.Pointer(unsafe.SliceData(b))), n); err != nil {
		setWorkingSet(p, wired)
		return err
	}
	wired += n
	return nil
}

func munlock(b []byte) {
	if len(b) == 0 {
		return
	}
	wireMu.Lock()
	defer wireMu.Unlock()
	if windows.VirtualUnlock(uintptr(unsafe.Pointer(unsafe.SliceData(b))), uintptr(len(b))) == nil {
		wired -= min(wired, uintptr(len(b)))
		setWorkingSet(windows.CurrentProcess(), wired)
	}
}

// setWorkingSet makes the working set's minimum the process's own plus locked bytes (its maximum
// at least as large, not a hard limit).
func setWorkingSet(p windows.Handle, locked uintptr) error {
	lo := base.min + locked
	hi := max(base.max, lo+(64<<20))
	return windows.SetProcessWorkingSetSizeEx(p, lo, hi, windows.QUOTA_LIMITS_HARDWS_MIN_DISABLE|windows.QUOTA_LIMITS_HARDWS_MAX_DISABLE)
}

var prefetchVirtualMemory = syscall.NewLazyDLL("kernel32.dll").NewProc("PrefetchVirtualMemory")

// willneed asks the system to read b's pages ahead (PrefetchVirtualMemory, as madvise's
// MADV_WILLNEED).
func willneed(b []byte) {
	if len(b) == 0 {
		return
	}
	entry := struct {
		addr uintptr
		size uintptr
	}{uintptr(unsafe.Pointer(unsafe.SliceData(b))), uintptr(len(b))}
	prefetchVirtualMemory.Call(uintptr(windows.CurrentProcess()), 1, uintptr(unsafe.Pointer(&entry)), 0)
}

// incore is whether every page of b is in memory; true, as it cannot tell here.
func incore([]byte) bool { return true }
