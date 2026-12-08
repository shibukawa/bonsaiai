//go:build (arm64 || amd64) && !windows

package qnn

func rpcmemLibrary(*Backend) string { return "" }
