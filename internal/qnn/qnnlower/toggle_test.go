//go:build arm64

package qnnlower_test

import (
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// TestGatedMLPSame builds programs (BONSAIAI_TEST_QNN_PROGRAMS, comma separated .mlpackage paths
// with their ranges) with qnnlower.GatedMLP off and on, runs both on the same inputs (random, of
// the size of a hidden state) and compares their outputs and times.
func TestGatedMLPSame(t *testing.T) {
	list := os.Getenv("BONSAIAI_TEST_QNN_PROGRAMS")
	if list == "" {
		t.Skip("BONSAIAI_TEST_QNN_PROGRAMS not set")
	}
	b := backend(t)
	toggle := &qnnlower.GatedMLP // BONSAIAI_TEST_QNN_TOGGLE=convtaps: qnnlower.ConvTaps
	if os.Getenv("BONSAIAI_TEST_QNN_TOGGLE") == "convtaps" {
		toggle = &qnnlower.ConvTaps
	}
	defer func() { *toggle = true }()
	for _, path := range strings.Split(list, ",") {
		outs := map[bool]map[string][]float32{}
		times := map[bool]time.Duration{}
		ops := map[bool]map[string]int{}
		for _, on := range []bool{false, true} {
			*toggle = on
			m, err := qnnlower.OpenPackage(b, path)
			if err != nil {
				t.Fatal(err)
			}
			ops[on] = m.Program.Ops
			rng := rand.New(rand.NewPCG(5, 6))
			names := make([]string, 0, len(m.In()))
			for name := range m.In() {
				names = append(names, name)
			}
			slices.Sort(names) // the same values to the same inputs in both builds
			for _, name := range names {
				buf := m.In()[name]
				x := make([]float32, len(buf)/2)
				for i := range x {
					x[i] = float32(rng.NormFloat64() * 0.5)
				}
				if strings.Contains(name, "mask") {
					clear(x)
				}
				vecops.F32ToF16(buf, x)
			}
			if err := m.Run(); err != nil {
				t.Fatal(err)
			}
			start := time.Now()
			for range 10 {
				if err := m.Run(); err != nil {
					t.Fatal(err)
				}
			}
			times[on] = time.Since(start) / 10
			outs[on] = map[string][]float32{}
			for name, buf := range m.Out() {
				x := make([]float32, len(buf)/2)
				vecops.F16ToF32(x, buf)
				outs[on][name] = x
			}
			m.Close()
		}
		worst, at := 0.0, ""
		for name, a := range outs[false] {
			bb := outs[true][name]
			var num, den float64
			for i := range a {
				d := float64(a[i] - bb[i])
				num, den = num+d*d, den+float64(a[i])*float64(a[i])
			}
			if den > 0 && math.Sqrt(num/den) > worst {
				worst, at = math.Sqrt(num/den), name
			}
		}
		t.Logf("%s: %v → %v a call (%d MLPs on integers, %d convolutions of taps), outputs' worst relative difference %.3g (%s)", path[strings.LastIndex(path, "/")+1:], times[false], times[true], ops[true]["mlps a16w8"], ops[true]["conv taps"], worst, at)
	}
}
