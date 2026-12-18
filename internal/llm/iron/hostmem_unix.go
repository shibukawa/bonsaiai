//go:build unix

package iron

import "syscall"

// hostAlloc is n bytes of zeroed memory outside Go's heap (anonymous pages, made resident as
// they are written): the host's copies of gpt-oss's keys and values grow to gigabytes at long
// contexts, and in the heap the collector's target (twice the live heap at GOGC 100) let as
// much again of garbage stay (a 130K prompt's process 21.5 GB, not 16). hostFree gives it back.
func hostAlloc(n int) []byte {
	b, err := syscall.Mmap(-1, 0, n, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
	if err != nil {
		return make([]byte, n)
	}
	return b
}

// hostFree gives back hostAlloc's b (a slice of the heap's where the mapping failed: nothing).
func hostFree(b []byte) { _ = syscall.Munmap(b) }
