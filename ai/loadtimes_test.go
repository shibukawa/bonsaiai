package ai

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// the tests' compiles (and the samples they seed) are kept in a file of their own, never in the
// machine's cache
func init() {
	dir, err := os.MkdirTemp("", "ai-load-times")
	if err != nil {
		panic(err)
	}
	compileTimesFile = func() string { return filepath.Join(dir, "compile-times.json") }
}

// TestCompileTimes: a compile is kept at once, by a function's time, and estimates a program of
// other functions and size; the programs not loaded add up, one loading counts what is left.
func TestCompileTimes(t *testing.T) {
	compiles.Lock()
	saved := compiles.samples
	compiles.samples, compiles.seeded, compiles.saved = nil, true, 0
	compiles.Unlock()
	t.Cleanup(func() { compiles.Lock(); compiles.samples = saved; compiles.Unlock() })
	a := Part{Name: "a.aimodel", Bytes: 100 << 20, Functions: 3, Compile: true}
	if compileEstimate(a) != 0 || compileLeft([]Part{a}, nil, nil) != 0 {
		t.Fatal("an estimate with no compile known")
	}
	noteCompile(Part{Name: "x.aimodel", Bytes: 100 << 20, Functions: 2}, time.Minute) // 30 s a function
	noteCompile(Part{Name: "y.aimodel", Bytes: 100 << 20}, 100*time.Millisecond)      // the cache's: not kept
	if b, err := os.ReadFile(compileTimesFile()); err != nil || !strings.Contains(string(b), `"functions":2`) {
		t.Fatalf("not kept: %s %v", b, err)
	}
	if got := compileEstimate(a); got != 90*time.Second {
		t.Errorf("3 functions: %v, want 1m30s", got)
	}
	if got := compileEstimate(Part{Bytes: 200 << 20}); got != time.Minute {
		t.Errorf("twice the size: %v, want 1m", got)
	}
	b := Part{Name: "b.aimodel", Bytes: 100 << 20, Compile: true}
	c := Part{Name: "c.aimodel", Bytes: 100 << 20, Compile: true}
	got := compileLeft([]Part{a, b, c, {Name: "other files", Bytes: 1 << 30}}, map[string]bool{"a.aimodel": true}, map[string]time.Time{"b.aimodel": time.Now().Add(-10 * time.Second)})
	if want := 20*time.Second + 30*time.Second; got < want-time.Second || got > want+time.Second {
		t.Errorf("left %v, want about %v", got, want)
	}
}
