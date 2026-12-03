//go:build arm64

package mxfp4

import "syscall"

// pfARMv82I8MM is PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE (winnt.h). On a Snapdragon X2 Plus it is
// reported, as the I8MM field of ID_AA64ISAR1_EL1 (bits 55-52, 1) the registry gives as
// HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0 "CP 4031" says. With SMMLA a prompt's 128
// rows of LFM2-8B-A1B's experts took 10.5-11.9 ms a layer against 21-27.
const pfARMv82I8MM = 66

// i8mm_other.go's i8mm says no on every arm64 but a Mac's; Windows asks the system. Set here, in
// a file of its own, as the Ming-Image recipe's version hashes the package's other files.
func init() {
	r, _, _ := syscall.NewLazyDLL("kernel32.dll").NewProc("IsProcessorFeaturePresent").Call(pfARMv82I8MM)
	haveI8MM = haveI8MM || r != 0
}
