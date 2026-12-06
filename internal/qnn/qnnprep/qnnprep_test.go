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
