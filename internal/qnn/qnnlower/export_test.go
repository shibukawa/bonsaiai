//go:build arm64

package qnnlower

// For the tests of package qnnlower_test (which reach the root package through internal/llm,
// and so cannot be inside the package the QNN backend imports).

func (m *Model) In() map[string][]byte  { return m.in }
func (m *Model) Out() map[string][]byte { return m.out }
func (m *Model) Run() error             { return m.run() }
func (m *Model) IOBytes() int           { return m.ioBytes() }
