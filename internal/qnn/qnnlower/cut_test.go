//go:build arm64

package qnnlower_test

import (
	"cmp"
	"math/rand/v2"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// TestCutTimes times a program (BONSAIAI_TEST_QNN_PROGRAM) cut after every BONSAIAI_TEST_QNN_STEP
// (20) of its operations (qnnlower.CutOps): the growth of the time between two cuts is what
// the operations between them cost.
func TestCutTimes(t *testing.T) {
	path := os.Getenv("BONSAIAI_TEST_QNN_PROGRAM")
	if path == "" {
		t.Skip("BONSAIAI_TEST_QNN_PROGRAM not set")
	}
	b := backend(t)
	step, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_STEP"), "20"))
	defer func() { qnnlower.CutOps = 0 }()
	var last time.Duration
	from, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_FROM"), "0"))
	to, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_TO"), "100000"))
	for n := max(step, from); n <= to; n += step {
		qnnlower.CutOps = n
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(5, 6))
		for _, buf := range m.In() {
			x := make([]float32, len(buf)/2)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.3)
			}
			vecops.F32ToF16(buf, x)
		}
		if err := m.Run(); err != nil {
			t.Logf("up to %4d ops: %v (%s)", n, err, m.Program.Cut)
			m.Close()
			continue
		}
		start := time.Now()
		for range 10 {
			if err := m.Run(); err != nil {
				t.Fatal(err)
			}
		}
		per := time.Since(start) / 10
		cut := m.Program.Cut
		m.Close()
		t.Logf("up to %4d ops: %8.3f ms (+%7.3f), ending at %s", n, float64(per.Microseconds())/1000, float64((per-last).Microseconds())/1000, cut)
		last = per
		if cut == "" {
			return
		}
	}
}
