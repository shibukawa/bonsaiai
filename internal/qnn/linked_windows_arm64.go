//go:build !noqnnbao

package qnn

import "github.com/shibukawa/bonsaiai/internal/qnn/qnnhtp"

// QnnHtp.dll, translated by Bao, is linked into windows/arm64 binaries: loading its image runs at
// start (the package's init, about 45 ms), so the build tag noqnnbao leaves it out.
func init() { linked = qnnhtp.SymbolAddr0 }
