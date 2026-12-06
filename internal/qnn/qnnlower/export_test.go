//go:build arm64

package qnnlower

import (
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/qnn"
)

// For the tests of package qnnlower_test (which reach the root package through internal/llm,
// and so cannot be inside the package the QNN backend imports).

// KeepBatchedConst sets keepBatchedConst.
func KeepBatchedConst(on bool) { keepBatchedConst = on }

func (m *Model) In() map[string][]byte  { return m.in }
func (m *Model) Out() map[string][]byte { return m.out }
func (m *Model) Run() error             { return m.run() }
func (m *Model) IOBytes() int           { return m.ioBytes() }

// LowerOps lowers the main function of the .mlpackage at path into a graph of b, not finalized,
// and returns the operations it added by type and whether it took an image model's rules.
func LowerOps(b *qnn.Backend, path string) (map[string]int, bool, error) {
	m, err := mlpackage.ReadModel(path)
	if err != nil {
		return nil, false, err
	}
	f, err := os.Open(filepath.Join(path, "Data", "com.apple.CoreML", "weights", "weight.bin"))
	if err != nil {
		return nil, false, err
	}
	defer f.Close()
	ctx, err := b.NewContext()
	if err != nil {
		return nil, false, err
	}
	defer ctx.Close()
	g, err := ctx.NewGraph("main", graphConfigs(Optimization)...)
	if err != nil {
		return nil, false, err
	}
	ranges, err := readRanges(path)
	if err != nil {
		return nil, false, err
	}
	p, err := lower(g, m.GetMlProgram().GetFunctions()["main"], f, ranges, rules{})
	if err != nil {
		return nil, false, err
	}
	return p.Ops, p.ImageRules, nil
}

// Tiles5 reports whether the program at path has a Tile the lowerer builds on four axes (tiles5).
func Tiles5(path string) bool {
	m, err := mlpackage.ReadModel(path)
	return err == nil && tiles5(m)
}

// SetPrecise lowers every program with PreciseActivations' rules, until the function it returns.
func SetPrecise() (restore func()) {
	forcePrecise = true
	return func() { forcePrecise = false }
}
