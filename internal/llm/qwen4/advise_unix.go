//go:build unix

package qwen4

import (
	"os"
	"unsafe"

	"golang.org/x/sys/unix"
)

// adviseRandom tells the system that b, a part of a mapped file, is read at random: a fault
// reads its page alone, not the pages around it (a token touches 16 rows of 68 bytes among
// 10.9 GB, and read ahead would fill the page cache with rows no token asks for).
func adviseRandom(b []byte) {
	if len(b) == 0 {
		return
	}
	// madvise takes a page's address: from the page b begins in
	off := int(uintptr(unsafe.Pointer(unsafe.SliceData(b))) % uintptr(os.Getpagesize()))
	start := unsafe.Add(unsafe.Pointer(unsafe.SliceData(b)), -off)
	_ = unix.Madvise(unsafe.Slice((*byte)(start), off+len(b)), unix.MADV_RANDOM)
}
