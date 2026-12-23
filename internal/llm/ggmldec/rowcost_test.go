package ggmldec

import (
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// rowCost times calls of k rows (every row's logits, as a check of drafts reads them) after a
// prompt: the median of runs calls, the first of each size left out (its graph is built then).
func rowCost(t *testing.T, m testLM, prompt []int32, runs int) {
	t.Helper()
	if _, err := m.Forward(prompt, false); err != nil {
		t.Fatal(err)
	}
	var base time.Duration
	for _, all := range []bool{true, false} {
		if !all && os.Getenv("BONSAIAI_TEST_ROWCOST_ALL") != "" {
			break
		}
		t.Logf("every row's logits: %v", all)
		for _, k := range rowSizes() {
			toks := make([]int32, k)
			for i := range toks {
				toks[i] = prompt[(i*7)%len(prompt)]
			}
			var d []time.Duration
			for r := range runs + 1 {
				t0 := time.Now()
				if _, err := m.Forward(toks, all && k > 1); err != nil {
					t.Fatalf("%d rows: %v", k, err)
				}
				if r > 0 {
					d = append(d, time.Since(t0))
				}
			}
			slices.Sort(d)
			med := d[len(d)/2]
			if k == 1 && all {
				base = med
			}
			t.Logf("%2d rows: %6.1f ms (min %.1f, max %.1f), %.2f steps", k, ms(med), ms(d[0]), ms(d[len(d)-1]), float64(med)/float64(base))
		}
	}
}

// rowSizes are the calls' rows: BONSAIAI_TEST_ROWCOST_ROWS (as "1,8"), else 1 to 16.
func rowSizes() []int {
	v := os.Getenv("BONSAIAI_TEST_ROWCOST_ROWS")
	if v == "" {
		return []int{1, 2, 4, 6, 8, 12, 16}
	}
	var ks []int
	for _, f := range strings.Split(v, ",") {
		k, err := strconv.Atoi(f)
		if err != nil || k < 1 {
			panic("BONSAIAI_TEST_ROWCOST_ROWS: " + v)
		}
		ks = append(ks, k)
	}
	return ks
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

// TestLFM3RowCost: what a check of k rows costs against a step (BONSAIAI_TEST_LFM3_GGUF).
func TestLFM3RowCost(t *testing.T) {
	m, tok := openLFM3(t, "", 4096)
	rowCost(t, m, tok.Encode(lfm3Text)[:300], 20)
}

// TestGemma4RowCost: the same for Gemma 4 (BONSAIAI_TEST_GEMMA4_GGUF).
func TestGemma4RowCost(t *testing.T) {
	m, tok := gemma4(t, "", 4096)
	rowCost(t, m, tok.Encode(gemma4Text)[:300], 20)
}

// promptCost times reading a prompt of n tokens from an empty cache (the median of runs).
func promptCost(t *testing.T, m testLM, all []int32, n, runs int) {
	t.Helper()
	if len(all) < n {
		t.Fatalf("%d tokens, %d wanted", len(all), n)
	}
	var d []time.Duration
	for r := range runs + 1 {
		m.Reset()
		t0 := time.Now()
		if _, err := m.Forward(all[:n], false); err != nil {
			t.Fatal(err)
		}
		if r > 0 {
			d = append(d, time.Since(t0))
		}
	}
	slices.Sort(d)
	med := d[len(d)/2]
	t.Logf("a prompt of %d tokens: %.0f ms (min %.0f), %.0f tokens/s", n, ms(med), ms(d[0]), float64(n)/med.Seconds())
}

func promptText(t *testing.T) string {
	b, err := os.ReadFile("../../../tools/ggml/calib/en.txt")
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestLFM3PromptCost(t *testing.T) {
	m, tok := openLFM3(t, "", 4096)
	promptCost(t, m, tok.Encode(promptText(t)), 2048, 5)
}

func TestGemma4PromptCost(t *testing.T) {
	m, tok := gemma4(t, "", 4096)
	promptCost(t, m, tok.Encode(promptText(t)), 2048, 5)
}

// TestQ35RowCostK: rowCost for FrogNano (BONSAIAI_TEST_Q35_GGUF).
func TestQ35RowCostK(t *testing.T) {
	m, tok := openTest(t, 4096)
	rowCost(t, m, tok.Encode(lfm3Text)[:300], 20)
}

// TestQwen4RowCost: rowCost for Qwen4 (BONSAIAI_TEST_QWEN4_GGUF).
func TestQwen4RowCost(t *testing.T) {
	m, tok := qwen4(t, "", 4096)
	rowCost(t, m, tok.Encode(lfm3Text)[:300], 10)
}
