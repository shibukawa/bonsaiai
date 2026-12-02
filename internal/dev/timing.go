package dev

import (
	"fmt"
	"io"
	"os"
	"slices"
	"sync"
	"time"
)

// BONSAIAI_DEV=timing's sums: each graph's runs (submit and wait) and the time between them,
// written to standard error every 5 seconds, on any backend (the root package's Request.Run) and
// for IRON's graphs (internal/llm/iron.Graph, a run a command, its loading, weight reads and
// copies as asides). What a step of a model costs a part, to compare NPUs
// (docs/design/performance.md). The callers read the switch (On("timing")).

type timingStat struct {
	n       int
	d       time.Duration
	in, out int   // a run's arguments' bytes
	bytes   int64 // an aside's bytes, summed
	aside   bool
}

// timingLog sums the runs and asides between two writes.
type timingLog struct {
	sync.Mutex
	w          io.Writer
	stats      map[string]*timingStat
	last, from time.Time
	gap        time.Duration
	calls      int
	idle       *time.Timer // writes what is left when no run follows (the end of a picture)
}

var tm = timingLog{w: os.Stderr}

// TimeRun counts a run of the graph name from t0 to t1, its arguments in and out bytes: in the
// runs, and in the time between runs (the host's, when the next starts within a second).
func TimeRun(name string, t0, t1 time.Time, in, out int) { tm.run(name, t0, t1, in, out) }

// TimeAside counts what a graph does besides its runs (a copy of its inputs to the device, a read
// of its weights, its loading) for d, over bytes: listed with the runs, not counted in them nor
// between them. It may come from another goroutine (a prefetch).
func TimeAside(name string, d time.Duration, bytes int64) { tm.aside(name, d, bytes) }

func (l *timingLog) stat(name string) *timingStat {
	if l.stats == nil {
		l.stats = map[string]*timingStat{}
	}
	s := l.stats[name]
	if s == nil {
		s = &timingStat{}
		l.stats[name] = s
	}
	return s
}

func (l *timingLog) aside(name string, d time.Duration, bytes int64) {
	l.Lock()
	defer l.Unlock()
	s := l.stat(name)
	s.aside = true
	s.n++
	s.d += d
	s.bytes += bytes
}

func (l *timingLog) run(name string, t0, t1 time.Time, in, out int) {
	l.Lock()
	defer l.Unlock()
	if l.from.IsZero() {
		l.from = t0
	}
	if !l.last.IsZero() && t0.Sub(l.last) < time.Second {
		l.gap += t0.Sub(l.last)
	}
	l.last = t1
	s := l.stat(name)
	s.n++
	s.d += t1.Sub(t0)
	s.in, s.out = in, out
	l.calls++
	if t1.Sub(l.from) >= 5*time.Second {
		l.write(t1)
		return
	}
	if l.idle == nil {
		l.idle = time.AfterFunc(idleWrite, l.flush)
	} else {
		l.idle.Reset(idleWrite)
	}
}

// idleWrite is how long after the last run the sums left are written.
const idleWrite = 2 * time.Second

// flush writes the sums left, if any run is among them.
func (l *timingLog) flush() {
	l.Lock()
	defer l.Unlock()
	if l.calls > 0 {
		l.write(l.last)
	}
}

// write writes the sums since the last write and starts again. l is locked.
func (l *timingLog) write(now time.Time) {
	names := make([]string, 0, len(l.stats))
	var sum time.Duration
	for n, s := range l.stats {
		names = append(names, n)
		if !s.aside {
			sum += s.d
		}
	}
	slices.Sort(names)
	fmt.Fprintf(l.w, "timing: %d runs, running %v, between runs %v, wall %v\n", l.calls, sum.Round(time.Millisecond), l.gap.Round(time.Millisecond), now.Sub(l.from).Round(time.Millisecond))
	for _, n := range names {
		s := l.stats[n]
		ms := float64(s.d.Microseconds()) / 1000 / float64(s.n)
		if !s.aside {
			if s.in == 0 && s.out == 0 { // a command of IRON's, its arguments the graph's
				fmt.Fprintf(l.w, "  %-60s %5d x %8.3f ms\n", n, s.n, ms)
			} else {
				fmt.Fprintf(l.w, "  %-60s %5d x %8.3f ms  in %8.1f KB out %8.1f KB\n", n, s.n, ms, float64(s.in)/1024, float64(s.out)/1024)
			}
			continue
		}
		line := fmt.Sprintf("  %-60s %5d x %8.3f ms  (aside)", n, s.n, ms)
		if s.bytes > 0 {
			line += fmt.Sprintf(" %8.1f MB", float64(s.bytes)/float64(s.n)/1e6)
			if s.d > 0 {
				line += fmt.Sprintf(" %6.1f GB/s", float64(s.bytes)/s.d.Seconds()/1e9)
			}
		}
		fmt.Fprintln(l.w, line)
	}
	l.stats, l.from, l.gap, l.calls = nil, time.Time{}, 0, 0
}
