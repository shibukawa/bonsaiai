//go:build !amd64

package flmdec

const havePackAVX512 = false

func packRowAVX512(dst *byte, src *uint16, n int) { panic("flmdec: no AVX-512") }

func foldTokAVX512(s *float32, k, kn *uint16, u, w *float32, alpha float32) {
	panic("flmdec: no AVX-512")
}

func bfpBlocksAVX512(dst *byte, src *float32, stride int, n int) { panic("flmdec: no AVX-512") }

func bfpBlocksBF16AVX512(dst *byte, a, b *uint16, stride int, n int) { panic("flmdec: no AVX-512") }
