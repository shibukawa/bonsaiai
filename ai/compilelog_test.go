package ai

import (
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/console"
)

// lines of log show --style compact --predicate 'process == "ANECompilerService"' on the M1
// (2026-11-29 to 12-01): FLUX.2 klein's edit compiling three functions on a thread, a program of
// one function in two regions on another, Core ML's procedures, the ends told at the end
const (
	editStart = `2026-12-01 00:17:17.988 Df ANECompilerService[878:291580] (ANECompiler) Start of compilation of procedure: s1024x1024_refh1_lZgJsLTPZE8xiLyqV4dHWQ_1_ANE_region_0_0
2026-12-01 00:17:17.988 Df ANECompilerService[878:291580] (ANECompiler) Start of compilation of procedure: s1024x1024_refh2_1xBcrj-StqtFPSn_tBVeNQ_2_ANE_region_0_0
2026-12-01 00:17:17.988 Df ANECompilerService[878:291580] (ANECompiler) Start of compilation of procedure: s1024x1024_refh3_WlSCUri2a1TYGkKSC6HIXA_3_ANE_region_0_0`
	editFirst = `2026-12-01 00:19:33.062 Df ANECompilerService[878:291580] (ANECompiler) Compiling procedure: s1024x1024_refh1_lZgJsLTPZE8xiLyqV4dHWQ_1_ANE_region_0_0 (s1024x1024_refh1_lZgJsLTPZE8xiLyqV4dHWQ_1_ANE_region_0_0)
2026-12-01 00:24:01.849 Df ANECompilerService[878:291580] (ANECompiler) Finished compiling procedure: s1024x1024_refh1_lZgJsLTPZE8xiLyqV4dHWQ_1_ANE_region_0_0
2026-12-01 00:24:01.891 Df ANECompilerService[878:291580] (ANECompiler) Compiling procedure: s1024x1024_refh2_1xBcrj-StqtFPSn_tBVeNQ_2_ANE_region_0_0 (s1024x1024_refh2_1xBcrj-StqtFPSn_tBVeNQ_2_ANE_region_0_0)`
	other = `2026-11-30 01:41:51.779 Df ANECompilerService[878:1b058f] (ANECompiler) Start of compilation of procedure: main_9wemocz7YmEwKSHhsD5JpQ_0_ANE_region_0_0
2026-11-30 01:41:51.779 Df ANECompilerService[878:1b058f] (ANECompiler) Start of compilation of procedure: main_9wemocz7YmEwKSHhsD5JpQ_0_ANE_region_1_0
2026-11-30 01:41:51.779 Df ANECompilerService[878:1b058f] (ANECompiler) Compiling procedure: main_9wemocz7YmEwKSHhsD5JpQ_0_ANE_region_0_0 (main_9wemocz7YmEwKSHhsD5JpQ_0_ANE_region_0_0)
2026-11-30 01:41:51.814 Df ANECompilerService[878:1b058f] (ANECompiler) Finished compiling procedure: main_9wemocz7YmEwKSHhsD5JpQ_0_ANE_region_0_0
2026-11-29 19:42:46.715 Df ANECompilerService[878:174add] (ANECompiler) Finished compiling procedure: main_ane_1024
2026-11-29 19:42:42.970 Df ANECompilerService[878:174add] (ANECompiler) End of compilation of procedure: s1024x1024_c512_rkum7LhYilDb9WnGdtHzIA_0_ANE_region_0_0
2026-11-29 19:42:46.715 Df ANECompilerService[878:174add] (ANECompiler) Dram Required for procedure s1024x1024_c512_rkum7LhYilDb9WnGdtHzIA_0_ANE_region_0_0 is 2044900856.
Filtering the log data using "process == "ANECompilerService""
Timestamp               Ty Process[PID:TID]`
	otherSecond = `2026-11-30 01:41:51.819 Df ANECompilerService[878:1b058f] (ANECompiler) Finished compiling procedure: main_9wemocz7YmEwKSHhsD5JpQ_0_ANE_region_1_0`
)

func feedLines(l *compileLog, lines string, at time.Time) {
	for _, line := range strings.Split(lines, "\n") {
		l.feed(line, at)
	}
}

// TestProcedureFunction: a procedure's function is its name before the hash, which may hold "_"
// and "-"; Core ML's names of no hash are of none.
func TestProcedureFunction(t *testing.T) {
	for proc, want := range map[string]string{
		"s768x1152_c512_y8ZZhOH3_lAGCcyqolp_mg_7_ANE_region_0_0":   "s768x1152_c512",
		"s1024x1024_refh2_1xBcrj-StqtFPSn_tBVeNQ_2_ANE_region_0_0": "s1024x1024_refh2",
		"main_9wemocz7YmEwKSHhsD5JpQ_0_ANE_region_1_0":             "main",
		"main_ane_1024": "",
	} {
		if got := procedureFunction(proc); got != want {
			t.Errorf("%s: %q, want %q", proc, got, want)
		}
	}
}

// TestCompileLog: the functions done of a compile are counted by its thread, matched by the
// program's functions' names; another compile at once is apart; one begun before the program's
// load is not its; the next compile on the same thread is a new one.
func TestCompileLog(t *testing.T) {
	l := newCompileLog()
	t0 := time.Now()
	edit := []string{"s1024x1024", "s1024x1024_refh1", "s1024x1024_refh2", "s1024x1024_refh3"}
	if _, ok := l.progress(edit, t0); ok {
		t.Fatal("a compile with nothing read")
	}
	feedLines(l, editStart, t0)
	feedLines(l, other, t0)
	st, ok := l.progress(edit, t0)
	if !ok || st.Done != 0 || st.Total != 3 || st.Compiling != "" {
		t.Errorf("begun: %+v %v", st, ok)
	}
	t1 := t0.Add(5 * time.Minute)
	feedLines(l, editFirst, t1)
	st, ok = l.progress(edit, t0)
	if !ok || st.Done != 1 || st.Total != 3 || st.Compiling != "s1024x1024_refh2" || !st.Since.Equal(t1) {
		t.Errorf("one done: %+v %v", st, ok)
	}
	// the program of one function in two regions: done when both are
	if st, ok := l.progress([]string{"main"}, t0); !ok || st.Done != 0 || st.Total != 1 {
		t.Errorf("one region of two: %+v %v", st, ok)
	}
	feedLines(l, otherSecond, t1)
	if st, ok := l.progress([]string{"main"}, t0); !ok || st.Done != 1 {
		t.Errorf("both regions: %+v %v", st, ok)
	}
	// a load begun after them: not its
	if _, ok := l.progress(edit, t0.Add(time.Hour)); ok {
		t.Error("a compile begun before the load taken")
	}
	// the next compile on the thread
	t2 := t0.Add(2 * time.Hour)
	feedLines(l, editStart, t2)
	if st, ok := l.progress(edit, t2); !ok || st.Done != 0 || st.Total != 3 {
		t.Errorf("the next compile: %+v %v", st, ok)
	}
	// a compile whose first lines were not read: its functions finished counted, the total not known
	m := newCompileLog()
	feedLines(m, editFirst, t1)
	if st, ok := m.progress(edit, t1); !ok || st.Done != 1 || st.Total != 0 {
		t.Errorf("no first lines: %+v %v", st, ok)
	}
}

// TestCompileShare: with the log, a program's share and time left go by its functions done; the
// time of one by those done, or the estimate's before one is.
func TestCompileShare(t *testing.T) {
	pt := Part{Name: "dit_double_2.aimodel", Compile: true, Functions: 9}
	t0 := time.Now()
	// no log: the estimate alone
	frac, left, detail, ok := compileShare(pt, 9*time.Minute, t0, t0.Add(3*time.Minute), compileState{}, false)
	if !ok || left != 6*time.Minute || frac < 0.33 || frac > 0.34 || detail != "9 functions, ~6m00s left (estimated)" {
		t.Errorf("no log: %v %v %q %v", frac, left, detail, ok)
	}
	// none done, the first 30 s in: a minute a function by the estimate
	frac, left, detail, _ = compileShare(pt, 9*time.Minute, t0, t0.Add(time.Minute), compileState{Compiling: "s512x512", Since: t0.Add(30 * time.Second)}, true)
	if left != 8*time.Minute+30*time.Second || frac < 0.055 || frac > 0.056 || detail != "0/9 functions, ~8m30s left (estimated)" {
		t.Errorf("none done: %v %v %q", frac, left, detail)
	}
	// 3 done in 11 minutes, the fourth a minute in: 3m40s a function
	frac, left, detail, _ = compileShare(pt, 9*time.Minute, t0, t0.Add(12*time.Minute), compileState{Done: 3, Compiling: "s768x1024", Since: t0.Add(11 * time.Minute)}, true)
	if want := 22*time.Minute - time.Minute; left != want || detail != "3/9 functions, ~"+console.Duration(want)+" left (estimated)" {
		t.Errorf("3 done: %v %q", left, detail)
	}
	if want := (3 + 1.0/(11.0/3)) / 9; frac < want-0.001 || frac > want+0.001 {
		t.Errorf("3 done: %v, want %v", frac, want)
	}
	// no estimate, none done: the count alone; all done: no time, not 100 % until the load ends
	if frac, left, detail, ok := compileShare(pt, 0, t0, t0.Add(time.Minute), compileState{}, true); !ok || frac != 0 || left != 0 || detail != "0/9 functions" {
		t.Errorf("no estimate: %v %v %q %v", frac, left, detail, ok)
	}
	if frac, left, detail, _ := compileShare(pt, 0, t0, t0.Add(time.Hour), compileState{Done: 3, Total: 3}, true); frac != 0.99 || left != 0 || detail != "3/3 functions" {
		t.Errorf("all done: %v %v %q", frac, left, detail)
	}
}

// TestProgressCompileLog: a program's row shows its functions compiled from the compiler's log,
// and the use's time left counts them.
func TestProgressCompileLog(t *testing.T) {
	compiles.Lock()
	saved := compiles.samples
	compiles.samples, compiles.seeded, compiles.saved = []compileSample{{Bytes: 100 << 20, Functions: 1, Seconds: 600}}, true, 0
	compiles.Unlock()
	t.Cleanup(func() { compiles.Lock(); compiles.samples = saved; compiles.Unlock() })
	planned := []Part{{Name: "dit_edit.aimodel", Bytes: 100 << 20, Here: true, Compile: true, Functions: 4,
		FunctionNames: []string{"s1024x1024", "s1024x1024_refh1", "s1024x1024_refh2", "s1024x1024_refh3"}}}
	l := newCompileLog()
	r := &itemReport{base: Progress{Use: "image", Model: "FLUX.2-klein-4B", Item: 1, Items: 1}, emit: func(Progress) {}, planned: planned, watch: l}
	r.set(StageCompile)
	bar := console.NewLoadBar(r.writer(), "  loading dit_edit.aimodel", 1<<20)
	defer bar.Done("")
	// the load began 10 minutes ago; its first function took 5, the second is 5 minutes in
	since := time.Now().Add(-10 * time.Minute)
	r.mu.Lock()
	r.parts[0].Since = since
	r.mu.Unlock()
	feedLines(l, editStart, since)
	feedLines(l, editFirst, since.Add(5*time.Minute))
	r.mu.Lock()
	pr := r.progress()
	r.mu.Unlock()
	if len(pr.Parts) != 1 {
		t.Fatalf("parts %+v", pr.Parts)
	}
	p := pr.Parts[0]
	if p.FunctionsDone != 1 || p.FunctionsTotal != 3 || !strings.HasPrefix(p.Detail, "1/3 functions, ~") {
		t.Errorf("the part: %+v", p)
	}
	// 5 minutes a function, 2 left, one 5 minutes in: about 5 minutes, not the estimate's 40 less 10
	if pr.Left < 4*time.Minute+50*time.Second || pr.Left > 5*time.Minute+10*time.Second {
		t.Errorf("left %v", pr.Left)
	}
}
