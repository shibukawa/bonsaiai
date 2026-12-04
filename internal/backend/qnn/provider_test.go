//go:build windows && arm64

package qnn

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/qnn"
)

// TestSharedBufferCloseFailedRegistration: a buffer whose registration with another graph failed
// (kept as nil, copied instead) closes without a panic, and leaves the graphs' lists.
func TestSharedBufferCloseFailedRegistration(t *testing.T) {
	own, other, third := &graph{}, &graph{}, &graph{}
	b := &sharedBuffer{s: &qnn.Shared{}, g: own, regs: map[*graph]*qnn.Shared{other: nil, third: {}}}
	own.shared = []*sharedBuffer{b}
	third.borrowed = []*sharedBuffer{b}
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
	if len(own.shared) != 0 || len(third.borrowed) != 0 || len(b.regs) != 0 {
		t.Fatalf("left: shared %d, borrowed %d, registrations %d", len(own.shared), len(third.borrowed), len(b.regs))
	}
}
