package flux2klein

import (
	"syscall"
	"unsafe"
)

// memoryGiB is the process's private bytes and the system's commit charge, in GiB.
func memoryGiB() (private, commit float64) {
	var c struct {
		cb                                                   uint32
		pageFaults                                           uint32
		peakWS, ws, peakPaged, paged, peakNonPaged, nonPaged uintptr
		pagefile, peakPagefile, private                      uintptr
	}
	c.cb = uint32(unsafe.Sizeof(c))
	p, _ := syscall.GetCurrentProcess()
	psapi := syscall.NewLazyDLL("psapi.dll")
	psapi.NewProc("GetProcessMemoryInfo").Call(uintptr(p), uintptr(unsafe.Pointer(&c)), uintptr(c.cb))
	var pi struct {
		cb                                                  uint32
		commitTotal, commitLimit, commitPeak, physTotal     uintptr
		physAvail, sysCache, kernTotal, kernPaged, kernNonP uintptr
		pageSize                                            uintptr
		handles, processes, threads                         uint32
	}
	pi.cb = uint32(unsafe.Sizeof(pi))
	psapi.NewProc("GetPerformanceInfo").Call(uintptr(unsafe.Pointer(&pi)), uintptr(pi.cb))
	return float64(c.private) / (1 << 30), float64(pi.commitTotal*pi.pageSize) / (1 << 30)
}
