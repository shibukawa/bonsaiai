//go:build !arm64

package decode

func decodeI8(dst, src []byte, groups int) { decodeI8Go(dst, src, groups) }

func decodeI4(dst, src []byte, groups int) { decodeI4Go(dst, src, groups) }
