package ai

import (
	"fmt"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/console"
)

// How far the Neural Engine's compiler is in a program of several functions, from its log
// (2026-12-01). Core AI's first load of a program compiles each of its functions (an image
// model's sizes) in ANECompilerService, one after another: FLUX.2 klein's dit_double_2 of 9 took
// 35 minutes on the M1, its row a guess all along. The service logs (log show on the M1):
//
//	Start of compilation of procedure: s1024x1024_c512_rkum7LhYilDb9WnGdtHzIA_0_ANE_region_0_0
//	(one for each procedure of the program, all at once when its compile begins)
//	Compiling procedure: s1024x1024_c512_rkum7LhYilDb9WnGdtHzIA_0_ANE_region_0_0 (…)
//	Finished compiling procedure: s1024x1024_c512_rkum7LhYilDb9WnGdtHzIA_0_ANE_region_0_0
//	(each in turn, 2 to 7 minutes apart for an image model's sizes)
//
// A procedure is a function's region on the Neural Engine: its name the function's, a hash of 22
// characters (base64url, "_" and "-" among them), the function's index and the region (a function
// split by an operation off the Neural Engine has region_1_0 too). End of compilation comes for
// all at the end, and tells nothing of the way. The names are all the log tells of what is
// compiled: the program, the process that asked are not in it. A compile is told from another's
// by the service's thread (a compile on one, its next on the same or another) and matched to a
// program by its functions' names (Part.FunctionNames), so that another process compiling a
// program of the same functions at the same time (another image model's sizes) could be taken
// for it; the newest begun since the program's load began is.

// procedureName parses a procedure's name: the function, the hash, its index and the region.
var procedureName = regexp.MustCompile(`^(.+)_[A-Za-z0-9_-]{22}_[0-9]+_ANE_region_[0-9]+_[0-9]+$`)

// procedureFunction is the function a procedure is of, "" for a name of another form (Core ML's
// programs name theirs main_ane_1024, with no hash).
func procedureFunction(proc string) string {
	m := procedureName.FindStringSubmatch(proc)
	if m == nil {
		return ""
	}
	return m[1]
}

// compileSessionsKept is how many compiles a compileLog keeps.
const compileSessionsKept = 32

// compileLog is what the Neural Engine's compiler logged of its compiles since it was read
// (feed): each compile's procedures and those finished.
type compileLog struct {
	mu       sync.Mutex
	sessions []*compileSession          // the last compileSessionsKept, the newest last
	current  map[string]*compileSession // by the service's thread
	// exited is closed when the command that reads the log has ended (startCompileLog)
	exited chan struct{}
}

// compileSession is a compile of a program: its procedures by their functions, those finished,
// the one compiling now.
type compileSession struct {
	start       time.Time
	procs       map[string]string // procedure → its function
	finished    map[string]bool
	busy        bool   // a procedure began or finished: a Start after it is the next compile's
	announced   bool   // its Start lines were read: procs are all it compiles
	compiling   string // the function compiling now, "" between them
	compilingAt time.Time
}

func newCompileLog() *compileLog {
	return &compileLog{current: map[string]*compileSession{}, exited: make(chan struct{})}
}

// feed takes a line of log stream --style compact of ANECompilerService, read at now:
//
//	2026-11-29 19:47:03.515 Df ANECompilerService[878:176741] (ANECompiler) Compiling procedure: NAME (NAME)
func (l *compileLog) feed(line string, now time.Time) {
	_, rest, ok := strings.Cut(line, "ANECompilerService[")
	if !ok {
		return
	}
	thread, rest, ok := strings.Cut(rest, "]")
	if !ok {
		return
	}
	if _, after, ok := strings.Cut(rest, "(ANECompiler) "); ok {
		rest = after
	}
	rest = strings.TrimSpace(rest)
	var kind, proc string
	for _, k := range []string{"Start of compilation of procedure: ", "Compiling procedure: ", "Finished compiling procedure: "} {
		if p, ok := strings.CutPrefix(rest, k); ok {
			kind, proc = k, p
			break
		}
	}
	if kind == "" {
		return
	}
	proc, _, _ = strings.Cut(proc, " ") // Compiling's name again, in parentheses
	fn := procedureFunction(proc)
	if fn == "" {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	s := l.current[thread]
	if s == nil || kind == "Start of compilation of procedure: " && s.busy {
		s = &compileSession{start: now, procs: map[string]string{}, finished: map[string]bool{}}
		l.current[thread] = s
		l.sessions = append(l.sessions, s)
		if n := len(l.sessions); n > compileSessionsKept {
			l.sessions = slices.Delete(l.sessions, 0, n-compileSessionsKept)
		}
	}
	s.procs[proc] = fn // a compile whose Start lines came before the log was read has them here
	switch kind {
	case "Start of compilation of procedure: ":
		s.announced = true
	case "Compiling procedure: ":
		s.busy, s.compiling, s.compilingAt = true, fn, now
	case "Finished compiling procedure: ":
		s.busy, s.compiling = true, ""
		s.finished[proc] = true
	}
}

// compileState is how far the compile of a program is, by its compiler's log.
type compileState struct {
	// Done is how many of its functions are compiled (each of their procedures finished), of
	// Total, those the compile has on the Neural Engine (0: not known, its first lines not read).
	// A program's function may have none there: FLUX.2 klein's edit compiled s1024x1024_refh1 to
	// refh3 of its four (2026-12-01).
	Done, Total int
	// Compiling is the function compiling now and since when, "" between two.
	Compiling string
	Since     time.Time
}

// progress is how far the compile of a program of functions (Part.FunctionNames) is that began
// at since or after: the newest compile of the log whose functions are all of them. false when
// none is seen (the compile has not begun, or the log tells nothing).
func (l *compileLog) progress(functions []string, since time.Time) (compileState, bool) {
	if l == nil || len(functions) == 0 {
		return compileState{}, false
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	// a second's slack: the log's lines are read a little after they are written
	from := since.Add(-time.Second)
	for k := len(l.sessions) - 1; k >= 0; k-- {
		s := l.sessions[k]
		if s.start.Before(from) {
			break
		}
		if len(s.procs) == 0 || !s.of(functions) {
			continue
		}
		left := map[string]bool{}
		seen := map[string]bool{}
		for proc, fn := range s.procs {
			seen[fn] = true
			if !s.finished[proc] {
				left[fn] = true
			}
		}
		st := compileState{Done: len(seen) - len(left), Compiling: s.compiling}
		if s.announced {
			st.Total = len(seen)
		}
		if s.compiling != "" {
			st.Since = s.compilingAt
		}
		return st, true
	}
	return compileState{}, false
}

// functionsOf is how many functions the program pt has, one at least.
func functionsOf(pt Part) int { return max(pt.Functions, len(pt.FunctionNames), 1) }

// compileShare is how far the compile of pt that began at since is at now: its share, the time
// left and its row's detail; false when nothing tells (no compile kept, no log). Without the
// log (logged false) it goes by the estimate (est, compileEstimate) alone. With it, by its
// functions compiled (st): a function takes the time the functions done took (the first's wait
// counted with them), or before one is done the estimate's share of a function, less what the
// one compiling has taken.
func compileShare(pt Part, est time.Duration, since, now time.Time, st compileState, logged bool) (frac float64, left time.Duration, detail string, ok bool) {
	n := functionsOf(pt)
	if logged && st.Total > 0 {
		n = st.Total
	}
	gone := now.Sub(since)
	if !logged {
		if est <= 0 {
			return 0, 0, "", false
		}
		detail = "~" + console.Duration(max(est-gone, 0)) + " left (estimated)"
		if n > 1 {
			detail = fmt.Sprintf("%d functions, %s", n, detail)
		}
		return pseudo(gone.Seconds() / est.Seconds()), max(est-gone, 0), detail, true
	}
	done := min(st.Done, n)
	var in time.Duration // of the function compiling
	if st.Compiling != "" && !st.Since.IsZero() {
		in = max(now.Sub(st.Since), 0)
	}
	var per time.Duration // a function's time
	switch {
	case done > 0:
		per = max(gone-in, 0) / time.Duration(done)
	case est > 0:
		per = est / time.Duration(n)
	}
	frac = float64(done) / float64(n)
	detail = fmt.Sprintf("%d/%d functions", done, n)
	if per > 0 {
		frac += min(in.Seconds()/per.Seconds(), 0.95) / float64(n)
		left = max(per*time.Duration(n-done)-in, 0)
		if done < n {
			detail += ", ~" + console.Duration(left) + " left (estimated)"
		}
	}
	return min(frac, 0.99), left, detail, true // done when the load is
}

// compilesFunctions reports whether a program of several functions is to compile (the
// compiler's log tells how far those are): one not compiled here, of an item not compiled.
func (p *Plan) compilesFunctions() bool {
	for _, it := range p.Items {
		if it.Compiled {
			continue
		}
		for _, pt := range it.Parts {
			if pt.Compile && !pt.Compiled && len(pt.FunctionNames) > 1 {
				return true
			}
		}
	}
	return false
}

// of reports whether the session's functions are all of functions.
func (s *compileSession) of(functions []string) bool {
	for _, fn := range s.procs {
		if !slices.Contains(functions, fn) {
			return false
		}
	}
	return true
}
