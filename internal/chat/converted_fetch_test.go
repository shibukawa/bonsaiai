package chat

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// slowSharer fetches an export (its manifest) slowly, counting its fetches.
type slowSharer struct{ fetches atomic.Int32 }

func (s *slowSharer) Fetch(ctx context.Context, export string) bool {
	s.fetches.Add(1)
	time.Sleep(50 * time.Millisecond)
	if err := os.MkdirAll(export, 0o755); err != nil {
		return false
	}
	return os.WriteFile(filepath.Join(export, "model.parts.json"), []byte("{}"), 0o644) == nil
}

func (s *slowSharer) Put(context.Context, string) {}

// A chat model's export that several take at once (a prepare's steps) is fetched once: the
// others wait and take it (two fetches into the same NAME.part left an export of part of its
// files with its mark, plamo-3-translate-0.8b, 2026-12-04).
func TestConvertedFetchesOnce(t *testing.T) {
	cacheHere(t)
	s := &slowSharer{}
	old := llm.SharedExports
	llm.SharedExports = s
	defer func() { llm.SharedExports = old }()
	out := filepath.Join(t.TempDir(), "x.coreai")
	var wg sync.WaitGroup
	var ok atomic.Int32
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if converted(context.Background(), out) {
				ok.Add(1)
			}
		}()
	}
	wg.Wait()
	if ok.Load() != 4 || s.fetches.Load() != 1 {
		t.Fatalf("%d of 4 had it, %d fetches; want 4, 1", ok.Load(), s.fetches.Load())
	}
}
