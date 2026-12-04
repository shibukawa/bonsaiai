//go:build !(darwin && arm64)

package mxfp4

// haveSME: the kernel is taken on macOS alone (its streaming mode's state over signals is
// the kernel's to keep).
const haveSME = false
