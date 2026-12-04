//go:build arm64

package mxfp4

//go:noescape
func smeTileASM(a, b *float32, k int, out *float32)

// smeTileKernel is the tile's products on ZA (sme_arm64.s), k > 0.
func smeTileKernel(a, b []float32, k int, out *[smeTile * smeTile]float32) {
	_, _ = a[k*smeTile-1], b[k*smeTile-1]
	smeTileASM(&a[0], &b[0], k, &out[0])
}
