package llm

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
)

// countingSharer fetches an export (a file in it) slowly, counting its fetches.
type countingSharer struct{ fetches atomic.Int32 }

func (s *countingSharer) Fetch(ctx context.Context, export string) bool {
	s.fetches.Add(1)
	time.Sleep(50 * time.Millisecond)
	if err := os.MkdirAll(export, 0o755); err != nil {
		return false
	}
	return os.WriteFile(filepath.Join(export, "manifest.json"), []byte("{}"), 0o644) == nil
}

func (s *countingSharer) Put(context.Context, string) {}

// The roles of a model that prepare one export at once fetch it once: the others wait and take it
// (two fetches into the same NAME.part left an export of part of its files, 2026-12-03).
func TestFetchExportOnceAtATime(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	s := &countingSharer{}
	old := SharedExports
	SharedExports = s
	defer func() { SharedExports = old }()
	export := filepath.Join(t.TempDir(), "x.coreai")
	var wg sync.WaitGroup
	var ok atomic.Int32
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if FetchExport(context.Background(), export, export+".done") {
				ok.Add(1)
			}
		}()
	}
	wg.Wait()
	if ok.Load() != 4 || s.fetches.Load() != 1 {
		t.Fatalf("%d of 4 had it, %d fetches; want 4, 1", ok.Load(), s.fetches.Load())
	}
}
