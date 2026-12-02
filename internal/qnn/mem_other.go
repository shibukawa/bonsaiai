//go:build arm64 && !windows

package qnn

func rpcmemLibrary(*Backend) string { return "" }
