//go:build (arm64 || amd64) && !windows

package qnn

// UserDriver returns "": the Hexagon NPU Runtime Driver exists only on Windows.
func (b *Backend) UserDriver() string { return "" }
