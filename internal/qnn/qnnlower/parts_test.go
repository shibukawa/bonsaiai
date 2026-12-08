//go:build arm64

package qnnlower_test

import (
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// TestPartsAgainstCPU runs programs (BONSAIAI_TEST_QNN_PARTS: .mlpackage paths, or a glob) on the
// HTP and on the CPU interpreter with the same inputs, and shows each output's relative error:
// where a lowering goes wrong in a model's parts. The inputs are normal values (x, the hidden
// states, times BONSAIAI_TEST_QNN_PARTS_SCALE: 1), zeros for the caches and windows, the rotary
// angles for rope inputs (cos and sin of random angles), and 0 for masks (or every other position
// BONSAIAI_TEST_QNN_PARTS_MASK, e.g. -1e4; BONSAIAI_TEST_QNN_PARTS_CAUSAL: row r sees keys 0 to r);
// the windows' rows (win_) are normal values too. BONSAIAI_TEST_QNN_PARTS_OUTLIER puts one large
// value in the first row (of the experts' output when the part takes one), _QK=Q,K spreads q and
// k, _EXTRA names MIL values inside to output and show for Inf and NaN, and _TIME=N times N calls.
// _INPUTS=PREFIX takes the inputs a run gave the program instead, PREFIX+NAME.f16 (fp16 bytes),
// for an input of that name there.
func TestPartsAgainstCPU(t *testing.T) {
	spec := os.Getenv("BONSAIAI_TEST_QNN_PARTS")
	if spec == "" {
		t.Skip("BONSAIAI_TEST_QNN_PARTS not set")
	}
	var paths []string
	for _, p := range strings.Split(spec, ",") {
		m, err := filepath.Glob(p)
		if err != nil {
			t.Fatal(err)
		}
		paths = append(paths, m...)
	}
	slices.SortFunc(paths, func(a, b string) int { return len(a) - len(b) })
	xScale := 1.0
	if v := os.Getenv("BONSAIAI_TEST_QNN_PARTS_SCALE"); v != "" {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			t.Fatal(err)
		}
		xScale = f
	}
	qkScale := map[string]float64{}
	if v := os.Getenv("BONSAIAI_TEST_QNN_PARTS_QK"); v != "" {
		var q, k float64
		fmt.Sscanf(v, "%g,%g", &q, &k)
		qkScale["q"], qkScale["k"] = q, k
	}
	var maskV float32
	if v := os.Getenv("BONSAIAI_TEST_QNN_PARTS_MASK"); v != "" {
		f, err := strconv.ParseFloat(v, 32)
		if err != nil {
			t.Fatal(err)
		}
		maskV = float32(f)
	}
	if v, err := strconv.Atoi(os.Getenv("BONSAIAI_TEST_QNN_PARTS_OPT")); err == nil {
		// the HTP compiler's optimization level (the engine's 3; 0 the driver's own)
		defer func(o int) { qnnlower.Optimization = o }(qnnlower.Optimization)
		qnnlower.Optimization = v
	}
	b := backend(t)
	for _, path := range paths {
		t.Run(filepath.Base(path), func(t *testing.T) {
			cpu, f, err := milcpu.OpenPackage(path)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			var extra []string
			if v := os.Getenv("BONSAIAI_TEST_QNN_PARTS_EXTRA"); v != "" {
				extra = strings.Split(v, ",") // MIL values inside to output and show (no reference)
			}
			m, err := qnnlower.OpenPackage(b, path, extra...)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			rng := rand.New(rand.NewPCG(1, 2))
			in := map[string]milcpu.Tensor{}
			// the inputs in the order of their names: the same values every run
			for _, name := range slices.Sorted(maps.Keys(cpu.Inputs())) {
				sh := cpu.Inputs()[name]
				n := 1
				for _, d := range sh {
					n *= d
				}
				v := make([]float32, n)
				recorded, err := os.ReadFile(os.Getenv("BONSAIAI_TEST_QNN_PARTS_INPUTS") + name + ".f16")
				switch {
				case os.Getenv("BONSAIAI_TEST_QNN_PARTS_INPUTS") != "" && err == nil && len(recorded) == 2*n:
					vecops.F16ToF32(v, recorded)
				case name == "step_valid":
					// every row a token (a random value flips the sign of the Gated DeltaNet's
					// decay, whose exp then overflows)
					for i := range v {
						v[i] = 1
					}
				case strings.Contains(name, "cos") || strings.Contains(name, "sin"):
					for i := range v {
						a := rng.Float64() * 2 * math.Pi
						if strings.Contains(name, "cos") {
							v[i] = float32(math.Cos(a))
						} else {
							v[i] = float32(math.Sin(a))
						}
					}
				case strings.Contains(name, "mask") && os.Getenv("BONSAIAI_TEST_QNN_PARTS_CAUSAL") != "" && len(sh) == 4:
					// row r sees keys 0 to r, the rest -1e4 (a prompt's first chunk)
					rows, keys := sh[2], sh[3]
					for r := range rows {
						for k := r + 1; k < keys; k++ {
							v[r*keys+k] = -1e4
						}
					}
				case strings.Contains(name, "mask") && maskV != 0:
					// every other position masked off (BONSAIAI_TEST_QNN_PARTS_MASK: its value)
					for i := range v {
						if i%2 == 1 {
							v[i] = maskV
						}
					}
				case strings.HasPrefix(name, "kv_") || strings.Contains(name, "mask"):
				case name == "x" || strings.HasPrefix(name, "moe_o_"):
					for i := range v {
						v[i] = float32(rng.NormFloat64() * xScale)
					}
					moe := false
					for n := range cpu.Inputs() {
						moe = moe || strings.HasPrefix(n, "moe_o_")
					}
					if o := os.Getenv("BONSAIAI_TEST_QNN_PARTS_OUTLIER"); o != "" && (name != "x" || !moe) {
						// one value of the first row this large, in the experts' output when the part
						// takes one, else in x (gpt-oss's layer 6's experts gave 41540)
						f, _ := strconv.ParseFloat(o, 32)
						v[0] = float32(f)
					}
				default:
					sc := 1.0
					if f, ok := qkScale[name]; ok { // BONSAIAI_TEST_QNN_PARTS_QK=Q,K: q's and k's spread
						sc = f
					}
					for i := range v {
						v[i] = float32(rng.NormFloat64() * sc)
					}
				}
				h := make([]byte, 2*n)
				vecops.F32ToF16(h, v)
				vecops.F16ToF32(v, h) // what the HTP takes
				in[name] = milcpu.Tensor{Shape: sh, Data: v}
				copy(m.In()[name], h)
			}
			inside := map[string][]float32{} // the extra values on the CPU
			want, err := cpu.Run(in, milcpu.Options{Value: func(name string, data []float32) {
				if slices.Contains(extra, name) {
					inside[name] = append([]float32(nil), data...)
				}
			}})
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Run(); err != nil {
				t.Fatal(err)
			}
			if n, _ := strconv.Atoi(os.Getenv("BONSAIAI_TEST_QNN_PARTS_REPEAT")); n > 0 {
				// the same compiled graph called n more times on the same inputs: how many calls'
				// outputs hold Inf or NaN, and how many differ from the first call's at all
				first := map[string][]byte{}
				for name, b := range m.Out() {
					first[name] = append([]byte(nil), b...)
				}
				bad, differ := 0, 0
				for range n {
					if err := m.Run(); err != nil {
						t.Fatal(err)
					}
					nan, diff := false, false
					for name, b := range m.Out() {
						v := make([]float32, len(b)/2)
						vecops.F16ToF32(v, b)
						for _, x := range v {
							if x != x || math.IsInf(float64(x), 0) {
								nan = true
								break
							}
						}
						diff = diff || !slices.Equal(b, first[name])
					}
					if nan {
						bad++
					}
					if diff {
						differ++
					}
				}
				t.Logf("%d more calls: %d with Inf or NaN, %d differ from the first", n, bad, differ)
			}
			if n, _ := strconv.Atoi(os.Getenv("BONSAIAI_TEST_QNN_PARTS_TIME")); n > 0 {
				// a call's time on the HTP, over n calls after the first
				start := time.Now()
				for range n {
					if err := m.Run(); err != nil {
						t.Fatal(err)
					}
				}
				t.Logf("%v a call", time.Since(start)/time.Duration(n))
			}
			for _, n := range extra {
				b, ok := m.Out()[n]
				if !ok {
					continue
				}
				got := make([]float32, len(b)/2)
				vecops.F16ToF32(got, b)
				bad, mx := 0, 0.0
				for _, x := range got {
					if math.IsInf(float64(x), 0) || x != x {
						bad++
					} else {
						mx = max(mx, math.Abs(float64(x)))
					}
				}
				rel := math.NaN()
				if w, ok := inside[n]; ok && len(w) == len(got) {
					var num, den float64
					for i := range w {
						d := float64(got[i]) - float64(w[i])
						num, den = num+d*d, den+float64(w[i])*float64(w[i])
					}
					rel = math.Sqrt(num / max(den, 1e-30))
				}
				t.Logf("inside %-16s %d values, %d Inf or NaN, largest finite %g, rel %.4f against the CPU", n, len(got), bad, mx, rel)
			}
			names := make([]string, 0, len(want))
			for n := range want {
				names = append(names, n)
			}
			slices.Sort(names)
			for _, n := range names {
				b, ok := m.Out()[n]
				if !ok {
					continue
				}
				got := make([]float32, len(b)/2)
				vecops.F16ToF32(got, b)
				w := want[n].Data
				var num, den float64
				for i := range min(len(got), len(w)) {
					d := float64(got[i]) - float64(w[i])
					num, den = num+d*d, den+float64(w[i])*float64(w[i])
				}
				rel := math.Sqrt(num / max(den, 1e-30))
				mark := ""
				if rel > 0.02 || math.IsNaN(rel) {
					mark = "  <-- off"
				}
				t.Logf("%-24s %v rel %.4f%s", n, want[n].Shape, rel, mark)
			}
		})
	}
}
