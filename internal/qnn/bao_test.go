//go:build qnnbao && windows && arm64

package qnn

// With -tags qnnbao the tests run on QnnHtp.dll translated by Bao (github.com/moriyoshi/bao) into
// internal/qnn/qnnhtp (its README.md, gen.sh), linked into the test binary and loaded from memory,
// with no BONSAIAI_QNN_LIB.

import "github.com/shibukawa/bonsaiai/internal/qnn/qnnhtp"

func init() {
	testLoad = func() (*API, error) { return LoadAddr(qnnhtp.SymbolAddr0()) }
}
