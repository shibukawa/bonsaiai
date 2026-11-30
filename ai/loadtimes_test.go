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
	if compileEstimate(a) != 0 || compileLeft([]Part{a}, nil, nil, nil) != 0 {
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
	got := compileLeft([]Part{a, b, c, {Name: "other files", Bytes: 1 << 30}}, map[string]bool{"a.aimodel": true}, map[string]time.Time{"b.aimodel": time.Now().Add(-10 * time.Second)}, nil)
	if want := 20*time.Second + 30*time.Second; got < want-time.Second || got > want+time.Second {
		t.Errorf("left %v, want about %v", got, want)
	}
}

// TestCompileTimesCompiledPrebuilt: a program compiled here before counts nothing and its load is
// not kept as a compile; a prebuilt one is estimated by the compiles a few times faster until a
// prebuilt's load is kept, then by those; a compile by the prebuilt ones' as many times slower.
func TestCompileTimesCompiledPrebuilt(t *testing.T) {
	compiles.Lock()
	saved := compiles.samples
	compiles.samples, compiles.seeded, compiles.saved = nil, true, 0
	compiles.Unlock()
	t.Cleanup(func() { compiles.Lock(); compiles.samples = saved; compiles.Unlock() })
	done := Part{Name: "done.aimodel", Bytes: 100 << 20, Compile: true, Compiled: true}
	noteCompile(done, time.Minute) // a cache's load that took long: not a compile
	if len(compiles.samples) != 0 {
		t.Fatalf("a compiled program's load kept: %+v", compiles.samples)
	}
	pb := Part{Name: "pb.aimodel", Bytes: 100 << 20, Compile: true, Prebuilt: true}
	if compileEstimate(pb) != 0 {
		t.Fatal("an estimate with nothing kept")
	}
	noteCompile(Part{Name: "x.aimodel", Bytes: 100 << 20}, 90*time.Second)
	if got := compileEstimate(pb); got != 30*time.Second {
		t.Errorf("prebuilt by a compile: %v, want 30s", got)
	}
	if got := compileEstimate(done); got != 0 {
		t.Errorf("compiled: %v, want none", got)
	}
	todo := Part{Name: "todo.aimodel", Bytes: 100 << 20, Compile: true}
	if got := compileLeft([]Part{done, todo, pb}, nil, nil, nil); got != 2*time.Minute {
		t.Errorf("left %v, want 2m (the compiled one none)", got)
	}
	noteCompile(Part{Name: "y.aimodel", Bytes: 100 << 20, Prebuilt: true}, 10*time.Second)
	if got := compileEstimate(pb); got != 10*time.Second {
		t.Errorf("prebuilt by a prebuilt's: %v, want 10s", got)
	}
	if got := compileEstimate(todo); got != 90*time.Second {
		t.Errorf("a compile by the compiles: %v, want 1m30s", got)
	}
	compiles.samples = compiles.samples[1:] // the prebuilt's alone
	if got := compileEstimate(todo); got != 30*time.Second {
		t.Errorf("a compile by a prebuilt's: %v, want 30s", got)
	}
	if got, want := ProgramsToCompile([]Part{done, todo, pb, {Name: "other files"}}), "2 of 3 programs"; got != want {
		t.Errorf("to compile %q, want %q", got, want)
	}
	if got := ProgramsToCompile([]Part{done}); got != "" {
		t.Errorf("all compiled: %q", got)
	}
}
