//go:build !(windows && arm64)

package qnn

import (
	"context"

	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/types"
)

// Enumerate finds nothing: the Hexagon NPU Runtime Driver is Windows on Arm's.
func (Provider) Enumerate(context.Context) ([]types.DeviceInfo, error) { return nil, nil }

// Open fails: there is no device.
func (Provider) Open(context.Context, types.DeviceInfo, backend.Options) (backend.Device, error) {
	return nil, types.ErrUnsupported
}

// HTPArch is "": there is no HTP.
func HTPArch() string { return "" }

// ValidateContext fails: there is no HTP.
func ValidateContext(string) error { return types.ErrUnsupported }

// Prebuild fails: contexts are compiled on a Snapdragon with Windows.
func Prebuild(context.Context, string, string, string) error { return types.ErrUnsupported }
