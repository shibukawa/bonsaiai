//go:build !unix

package iron

// hostAlloc is n bytes of zeroed memory (the heap's here; hostmem_unix.go's outside it).
func hostAlloc(n int) []byte { return make([]byte, n) }

func hostFree([]byte) {}
