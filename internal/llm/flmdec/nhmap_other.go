//go:build !unix

package flmdec

// mapFile maps nothing here: the tensors are read (NHGGUF.Q8 copies).
func mapFile(path string) ([]byte, error) { return nil, nil }

func unmapFile([]byte) {}
