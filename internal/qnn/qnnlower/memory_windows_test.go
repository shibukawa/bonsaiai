//go:build windows && arm64

package qnnlower_test

import (
	"os"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// committed is the system's commit charge in bytes (the commit limit less what is left of it).
func committed(t *testing.T) int64 {
	t.Helper()
	var s struct {
		length, load                                                         uint32
		totalPhys, availPhys, totalPage, availPage, totalV, availV, availExt uint64
	}
	s.length = uint32(unsafe.Sizeof(s))
	if r, _, err := syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx").Call(uintptr(unsafe.Pointer(&s))); r == 0 {
		t.Fatal(err)
	}
	return int64(s.totalPage - s.availPage)
}

// TestPartsMemory compiles each program of BONSAIAI_TEST_QNN_PARTS (.mlpackage paths, comma
// separated), reads its context back from the binary as a run loads it, and shows the binary's
// size beside what the system's commit charge grew by while it is loaded: what the HTP holds for
// it (the driver's shared memory is no process's). BONSAIAI_TEST_QNN_PARTS_OPT is the compiler's
// optimization level (3, as the engine's), BONSAIAI_TEST_QNN_PARTS_OFF the lowerings to leave out
// (gatedmlp, convtaps, rowsform, linearconv, normunscaled). With BONSAIAI_TEST_QNN_PARTS_KEEP
// every program stays loaded, and the commit charge grows over all of them: what a run holds of
// a program of several parts.
func TestPartsMemory(t *testing.T) {
	spec := os.Getenv("BONSAIAI_TEST_QNN_PARTS")
	if spec == "" {
		t.Skip("BONSAIAI_TEST_QNN_PARTS not set")
	}
	opt := 3
	if v, err := strconv.Atoi(os.Getenv("BONSAIAI_TEST_QNN_PARTS_OPT")); err == nil {
		opt = v
	}
	defer func(o int) { qnnlower.Optimization = o }(qnnlower.Optimization)
	qnnlower.Optimization = opt
	for _, off := range strings.Split(os.Getenv("BONSAIAI_TEST_QNN_PARTS_OFF"), ",") {
		for name, p := range map[string]*bool{"gatedmlp": &qnnlower.GatedMLP, "convtaps": &qnnlower.ConvTaps, "rowsform": &qnnlower.RowsForm, "linearconv": &qnnlower.LinearConv, "normunscaled": &qnnlower.NormUnscaled} {
			if off == name {
				defer func(p *bool, v bool) { *p = v }(p, *p)
				*p = false
			}
		}
	}
	b := backend(t)
	keep := os.Getenv("BONSAIAI_TEST_QNN_PARTS_KEEP") != ""
	start, total := committed(t), 0
	for _, path := range strings.Split(spec, ",") {
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Fatal(err)
		}
		bin, err := m.Binary()
		if err != nil {
			t.Fatal(err)
		}
		meta := m.Meta()
		m.Close()
		time.Sleep(500 * time.Millisecond)
		before := committed(t)
		l, err := qnnlower.LoadBinary(b, bin, meta)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.Run(); err != nil {
			t.Fatal(err)
		}
		held := committed(t) - before
		total += len(bin)
		if keep {
			defer l.Close()
		} else {
			l.Close()
		}
		name := path[strings.LastIndexAny(path, `/\`)+1:]
		t.Logf("%-52s binary %7.1f MiB, commit %+8.1f MiB (%.2f times)", name, float64(len(bin))/(1<<20), float64(held)/(1<<20), float64(held)/float64(len(bin)))
	}
	if keep {
		t.Logf("all %d kept: binaries %.2f GiB, commit %+.2f GiB", len(strings.Split(spec, ",")), float64(total)/(1<<30), float64(committed(t)-start)/(1<<30))
	}
}
