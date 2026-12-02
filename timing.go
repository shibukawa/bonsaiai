package bonsaiai

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
)

// timing (BONSAIAI_DEV=timing) sums each graph's runs (Request.Run: submit and wait) and the
// time between them, and writes them to stderr every 5 seconds: what a step of a model costs a
// part on any backend, to compare NPUs (docs/design/performance.md).
var timing = devenv.On("timing")

type timingStat struct {
	n       int
	d       time.Duration
	in, out int // the arguments' bytes a run
}

var tm struct {
	sync.Mutex
	stats      map[string]*timingStat
	last, from time.Time
	gap        time.Duration
	calls      int
}

// graphName is what timing calls a graph: its folder and file, and its function.
func graphName(src GraphSource) string {
	n := filepath.Base(filepath.Dir(src.Path)) + "/" + filepath.Base(src.Path)
	if src.Function != "" {
		n += ":" + src.Function
	}
	return n
}

func recordRun(g *Graph, t0, t1 time.Time) {
	tm.Lock()
	defer tm.Unlock()
	if tm.stats == nil {
		tm.stats = map[string]*timingStat{}
	}
	if tm.from.IsZero() {
		tm.from = t0
	}
	if !tm.last.IsZero() && t0.Sub(tm.last) < time.Second {
		tm.gap += t0.Sub(tm.last)
	}
	tm.last = t1
	s := tm.stats[g.name]
	if s == nil {
		s = &timingStat{}
		for _, a := range g.args {
			if a.Kind == ArgInput {
				s.in += a.Bytes
			} else {
				s.out += a.Bytes
			}
		}
		tm.stats[g.name] = s
	}
	s.n++
	s.d += t1.Sub(t0)
	tm.calls++
	if t1.Sub(tm.from) < 5*time.Second {
		return
	}
	names := make([]string, 0, len(tm.stats))
	var sum time.Duration
	for n, s := range tm.stats {
		names = append(names, n)
		sum += s.d
	}
	slices.Sort(names)
	fmt.Fprintf(os.Stderr, "timing: %d runs, running %v, between runs %v, wall %v\n", tm.calls, sum.Round(time.Millisecond), tm.gap.Round(time.Millisecond), t1.Sub(tm.from).Round(time.Millisecond))
	for _, n := range names {
		s := tm.stats[n]
		fmt.Fprintf(os.Stderr, "  %-60s %5d x %8.3f ms  in %8.1f KB out %8.1f KB\n", n, s.n, float64(s.d.Microseconds())/1000/float64(s.n), float64(s.in)/1024, float64(s.out)/1024)
	}
	tm.stats, tm.from, tm.gap, tm.calls = nil, time.Time{}, 0, 0
}
