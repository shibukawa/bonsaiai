package flmdec

//go:noescape
func bfpBlocksAVX512(dst *byte, src *float32, stride int, n int)

//go:noescape
func bfpBlocksBF16AVX512(dst *byte, a, b *uint16, stride int, n int)
