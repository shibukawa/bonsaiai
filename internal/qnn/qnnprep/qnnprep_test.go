package qnnprep

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/qnn/qairt"
)

// The compiler's stages and notes are left out of the log, its errors kept.
func TestQuiet(t *testing.T) {
	var b bytes.Buffer
	q := quiet(&b)
	q.Write([]byte("Starting stage: Optimization\nCompleted stage: Optimization (1 us)\n <W> HTP arch will be deprecated\n <E> Failed to get library path from the function pointer.\nread_total_bytes=1\n\n"))
	q.Write([]byte("====== DDR bandwidth summary ======\nspill_bytes=0\n  [2] C:\\x\\conv_tile_cost.cc:737:WARNING:Could not find ncvt\n [#    ]   2% [##   ]   4%\n[1/2] a.qnn"))
	q.Write([]byte(" for the HTP v81\n <E> Unsupported op\n"))
	q.Write([]byte("tail"))
	q.Flush()
	if got, want := b.String(), "[1/2] a.qnn for the HTP v81\n <E> Unsupported op\ntail\n"; got != want {
		t.Errorf("%q, want %q", got, want)
	}
}

func TestModuleOf(t *testing.T) {
	if got := moduleOf([]byte("// x\nmodule github.com/shibukawa/bonsaiai\n\ngo 1.26\n")); got != module {
		t.Errorf("%q", got)
	}
}

// Run compiles QV_PREP_PROGRAM (an .mlpackage) for v81 and v73 with the pinned QAIRT taken into
// the cache, through the x86-64 helper on Windows on Arm (BONSAIAI_TEST_QNN_PREP).
func TestRun(t *testing.T) {
	prog := os.Getenv("QV_PREP_PROGRAM")
	if os.Getenv("BONSAIAI_TEST_QNN_PREP") == "" || prog == "" {
		t.Skip("BONSAIAI_TEST_QNN_PREP and QV_PREP_PROGRAM not set")
	}
	root := os.Getenv(cache.RootEnv)
	if root == "" {
		root = t.TempDir()
	}
	vs := qairt.Versions()
	lib, err := qairt.Fetch(context.Background(), root, vs[len(vs)-1], os.Stderr)
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	var jobs []Job
	var log strings.Builder
	for _, arch := range []int{81, 73} {
		jobs = jobs[:0]
		o := filepath.Join(out, "v"+string(rune('0'+arch/10))+string(rune('0'+arch%10))+".qnn")
		jobs = append(jobs, Job{Program: prog, Out: o})
		if err := Run(context.Background(), Request{Lib: lib, Arch: arch, VTCM: 8, Opt: 3, Jobs: jobs}, filepath.Join(root, "tools"), &log); err != nil {
			t.Fatalf("%v\n%s", err, log.String())
		}
		for _, f := range []string{o, o + ".json"} {
			if fi, err := os.Stat(f); err != nil || fi.Size() == 0 {
				t.Fatalf("%s: %v", f, err)
			}
		}
	}
	t.Log(log.String())
	a, _ := os.ReadFile(filepath.Join(out, "v81.qnn"))
	b, _ := os.ReadFile(filepath.Join(out, "v73.qnn"))
	if bytes.Equal(a, b) {
		t.Error("the contexts for v81 and v73 are the same")
	}
}

// A run's jobs are shared between the helpers that compile at once: every job once, numbered by
// its place, the largest programs apart, each helper's in the run's order.
func TestShare(t *testing.T) {
	sizes := map[string]int64{"a": 10, "b": 900, "c": 10, "d": 800, "e": 10, "f": 700, "g": 10}
	var jobs []Job
	for _, n := range []string{"a", "b", "c", "d", "e", "f", "g"} {
		jobs = append(jobs, Job{Program: n, Out: n + ".qnn"})
	}
	size := func(p string) int64 { return sizes[p] }
	got := share(jobs, 3, size)
	if len(got) != 3 {
		t.Fatalf("%d helpers: %v", len(got), got)
	}
	seen := map[string]int{}
	for _, js := range got {
		big, last := 0, 0
		for _, j := range js {
			seen[j.Program] = j.N
			if sizes[j.Program] > 100 {
				big++
			}
			if j.N <= last {
				t.Errorf("a helper's jobs out of order: %v", js)
			}
			last = j.N
		}
		if big != 1 {
			t.Errorf("a helper with %d of the three large programs: %v", big, js)
		}
	}
	for i, j := range jobs {
		if seen[j.Program] != i+1 {
			t.Errorf("%s is job %d, want %d", j.Program, seen[j.Program], i+1)
		}
	}
	// one helper, and more helpers than jobs
	if one := share(jobs, 1, size); len(one) != 1 || len(one[0]) != len(jobs) || one[0][6].N != 7 {
		t.Errorf("one helper: %v", one)
	}
	if many := share(jobs[:2], 5, size); len(many) != 2 {
		t.Errorf("two jobs between five helpers: %v", many)
	}
	if none := share(nil, 3, size); len(none) != 1 || len(none[0]) != 0 {
		t.Errorf("no jobs: %v", none)
	}
}

func TestWorkers(t *testing.T) {
	t.Setenv(WorkersEnv, "")
	if w := workers(1); w != 1 {
		t.Errorf("one job: %d helpers", w)
	}
	if w := workers(100); w < 1 || w > 3 {
		t.Errorf("%d helpers by default", w)
	}
	t.Setenv(WorkersEnv, "5")
	if w := workers(100); w != 5 {
		t.Errorf("%s=5: %d helpers", WorkersEnv, w)
	}
	if w := workers(2); w != 2 {
		t.Errorf("two jobs: %d helpers", w)
	}
	t.Setenv(WorkersEnv, "x")
	if w := workers(100); w < 1 || w > 3 {
		t.Errorf("a value that is no number: %d helpers", w)
	}
}
