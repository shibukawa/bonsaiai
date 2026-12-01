package ai

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
)

// The compiles of the programs this machine made before, kept in the cache for the estimates of
// the next prepares: how long a program compiles goes with its size, its functions (each size of
// a picture is one, each compiled) and the machine's Neural Engine. A process alone knew nothing
// until its first compile, and an estimate by the bytes alone took FLUX.2 klein's dit_double_2 of
// 9 functions (half an hour on the M1) for one of 1 (two minutes) (2026-12-01).

// compileSample is a program's compile: its bytes, its functions and its time.
type compileSample struct {
	Bytes     int64   `json:"bytes"`
	Functions int     `json:"functions"`
	Seconds   float64 `json:"seconds"`
	// Prebuilt: the load finished a prebuilt program (Part.Prebuilt), not a compile from the
	// program's bytecode.
	Prebuilt bool `json:"prebuilt,omitempty"`
}

// perFunction is the sample's time a function.
func (s compileSample) perFunction() float64 { return s.Seconds / float64(max(s.Functions, 1)) }

// compileKept is how many of the last compiles the file keeps; slowCompile the shortest load
// that is a compile (a shorter one was the compiler's cache's, and tells nothing).
const (
	compileKept = 300
	slowCompile = time.Second
)

var compiles struct {
	sync.Mutex
	seeded  bool
	samples []compileSample
	saved   int // how many the file was last written with
}

// compileTimesFile is where they are kept (a test's own file in the tests).
var compileTimesFile = func() string { return filepath.Join(cache.Root(), "work", "compile-times.json") }

// seedCompileTimes reads the compiles kept, once a process, and gives the console's load bars
// their times too (by the bytes alone).
func seedCompileTimes() {
	compiles.Lock()
	defer compiles.Unlock()
	if compiles.seeded {
		return
	}
	compiles.seeded = true
	b, err := os.ReadFile(compileTimesFile())
	if err != nil {
		return
	}
	var ss []compileSample
	if json.Unmarshal(b, &ss) != nil {
		return
	}
	compiles.samples = append(ss, compiles.samples...)
	compiles.saved = len(compiles.samples)
	var cs []console.LoadSample
	for _, s := range ss {
		// the console's bars go by a program's load: a function's time, the program's bytes
		cs = append(cs, console.LoadSample{Bytes: s.Bytes, Seconds: s.perFunction()})
	}
	console.SeedLoadSamples(cs)
}

// noteCompile keeps the load of part that took d, when it was a compile, and writes the file at
// once: a prepare stopped while a program compiles ends without Run returning (the compile is not
// cut off), and kept none at its end (2026-12-01).
//
// A program planned as compiled already (Part.Compiled) is not kept: its load was the cache's,
// however long it took.
func noteCompile(part Part, d time.Duration) {
	if d < slowCompile || part.Bytes <= 0 || part.Compiled {
		return
	}
	compiles.Lock()
	defer compiles.Unlock()
	compiles.samples = append(compiles.samples, compileSample{Bytes: part.Bytes, Functions: max(part.Functions, 1), Seconds: d.Seconds(), Prebuilt: part.Prebuilt})
	saveCompileTimes()
}

// saveCompileTimes writes the last compileKept compiles; nothing when none is new or it cannot
// (a cache read only). compiles is held.
func saveCompileTimes() {
	ss := compiles.samples
	if len(ss) == 0 || len(ss) == compiles.saved {
		return
	}
	compiles.saved = len(ss)
	ss = ss[max(len(ss)-compileKept, 0):]
	b, err := json.Marshal(ss)
	if err != nil {
		return
	}
	f := compileTimesFile()
	if os.MkdirAll(filepath.Dir(f), 0o755) != nil {
		return
	}
	tmp := f + ".tmp"
	if os.WriteFile(tmp, b, 0o644) == nil {
		os.Rename(tmp, f)
	}
}

// prebuiltSpeedup is how many times faster a prebuilt program finishes than its program compiles
// on the device, for the estimate of a prebuilt one when no prebuilt's load is kept yet: 3 to 5
// times for a large program (docs/design/apple-coreai.md); the lower, the estimate the longer.
const prebuiltSpeedup = 3

// compileEstimate is how long compiling part takes: the time a function of the compile kept
// nearest in size (the last of them), in proportion to the sizes, times its functions; 0 when
// none is kept. A prebuilt part goes by the prebuilt programs' loads kept, else by the compiles
// a few times faster (prebuiltSpeedup); a compile by the compiles, else by the prebuilt ones'
// as many times slower. None for a part compiled already (Part.Compiled).
func compileEstimate(part Part) time.Duration {
	if part.Compiled {
		return 0
	}
	compiles.Lock()
	defer compiles.Unlock()
	bytes := max(part.Bytes, 1<<20)
	nearest := func(prebuilt bool) int {
		best, dist := -1, 0.0
		for i, s := range compiles.samples {
			if s.Prebuilt != prebuilt {
				continue
			}
			if d := math.Abs(math.Log(float64(bytes) / float64(max(s.Bytes, 1<<20)))); best < 0 || d <= dist {
				best, dist = i, d
			}
		}
		return best
	}
	scale := 1.0
	best := nearest(part.Prebuilt)
	if best < 0 {
		if best = nearest(!part.Prebuilt); best < 0 {
			return 0
		}
		scale = prebuiltSpeedup
		if part.Prebuilt {
			scale = 1.0 / prebuiltSpeedup
		}
	}
	s := compiles.samples[best]
	sec := s.perFunction() * float64(bytes) / float64(max(s.Bytes, 1<<20)) * float64(max(part.Functions, 1)) * scale
	return time.Duration(sec * float64(time.Second))
}

// compileLeft is about how long compiling parts takes still: the estimate of each program not
// loaded yet (loaded: by name) nor compiled before (Part.Compiled), less the time gone of one
// loading now (since), or what the compiler's log tells of it (known: by name, compileShare); 0
// when a program has no estimate (no compile of this machine tells yet).
func compileLeft(parts []Part, loaded map[string]bool, since map[string]time.Time, known map[string]time.Duration) time.Duration {
	var left time.Duration
	for _, pt := range parts {
		if !pt.Compile || pt.Compiled || loaded[pt.Name] {
			continue
		}
		if l, ok := known[pt.Name]; ok {
			left += l
			continue
		}
		est := compileEstimate(pt)
		if est == 0 {
			return 0
		}
		if t, ok := since[pt.Name]; ok {
			est = max(est-time.Since(t), 0)
		}
		left += est
	}
	return left
}

// pseudo is the share shown of a compile after x of its estimated time, as the console's load
// bars show it: the time itself up to 0.8, then ever slower toward 1, never done.
func pseudo(x float64) float64 {
	if x <= 0.8 {
		return max(x, 0)
	}
	return 1 - 0.04/(x-0.6)
}
