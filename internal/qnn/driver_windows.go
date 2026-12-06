//go:build windows && (arm64 || amd64)

package qnn

import "golang.org/x/sys/windows"

// UserDriver returns the path of the Hexagon NPU Runtime Driver library (HtpUsrDrv.dll, in the
// NPU driver's folder) when QnnHtp.dll has loaded it, or "" when the backend runs on the
// libraries shipped beside QnnHtp.dll (the traditional path).
func (b *Backend) UserDriver() string {
	var h windows.Handle
	name, err := windows.UTF16PtrFromString("HtpUsrDrv.dll")
	if err != nil {
		return ""
	}
	if err := windows.GetModuleHandleEx(windows.GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, name, &h); err != nil {
		return ""
	}
	buf := make([]uint16, windows.MAX_LONG_PATH)
	n, err := windows.GetModuleFileName(h, &buf[0], uint32(len(buf)))
	if err != nil {
		return ""
	}
	return windows.UTF16ToString(buf[:n])
}
