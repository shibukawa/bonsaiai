//go:build arm64

package mxfp4

import "syscall"

// haveSME is whether the CPU has SME (Apple's M4 and later) with 512-bit streaming vectors, the
// kernel's.
var haveSME = func() bool {
	v, err := syscall.SysctlUint32("hw.optional.arm.FEAT_SME")
	if err != nil || v != 1 {
		return false
	}
	svl, err := syscall.SysctlUint32("hw.optional.arm.sme_max_svl_b")
	return err == nil && svl == 64
}()
