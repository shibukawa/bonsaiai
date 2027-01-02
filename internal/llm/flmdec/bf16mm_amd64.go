package flmdec

//go:noescape
func kernelBF16(a, b *uint32, c *float32, kp, ldc int)

func bfKernel(a, b []uint32, c []float32, kp, ldc int) {
	if !haveBF16 || kp == 0 {
		bfKernelGo(a, b, c, kp, ldc)
		return
	}
	_, _, _ = a[kp*bfMR-1], b[kp*bfNR-1], c[(bfMR-1)*ldc+bfNR-1]
	kernelBF16(&a[0], &b[0], &c[0], kp, ldc)
}
