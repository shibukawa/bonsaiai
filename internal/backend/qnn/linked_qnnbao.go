//go:build qnnbao && windows && arm64

package qnn

import (
	"github.com/shibukawa/bonsaiai/internal/qnn"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnhtp"
)

func init() {
	linked = func() (*qnn.API, error) { return qnn.LoadAddr(qnnhtp.SymbolAddr0()) }
}
