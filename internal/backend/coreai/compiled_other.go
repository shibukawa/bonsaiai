//go:build !darwin

package coreai

// Compiled is false off a Mac: no Core AI, nothing compiled for it.
func Compiled(dir string) bool { return false }

// PrebuiltOff is true off a Mac: no prebuilt program is taken.
func PrebuiltOff() bool { return true }
