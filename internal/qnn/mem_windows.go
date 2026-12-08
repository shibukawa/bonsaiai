//go:build windows && (arm64 || amd64)

package qnn

import (
	"os"
	"path/filepath"
)

// rpcmemLibrary is the NPU driver's libcdsprpc.dll, in the folder above HtpUsrDrv.dll.
func rpcmemLibrary(b *Backend) string {
	d := b.UserDriver()
	if d == "" {
		return ""
	}
	p := filepath.Join(filepath.Dir(filepath.Dir(d)), "libcdsprpc.dll")
	if _, err := os.Stat(p); err != nil {
		return ""
	}
	return p
}
