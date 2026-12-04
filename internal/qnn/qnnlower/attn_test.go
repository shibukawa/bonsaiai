//go:build arm64

package qnnlower_test

import (
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm/paged"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// TestAttentionSpeed times the attention program of a model split at its attention (LFM3-1.7B's
// shape: 16 heads on 4 kv heads of 128) on the HTP, for the rows and chunks of
// BONSAIAI_TEST_QNN_ATTN ("8x8192,128x8192"), at the optimization BONSAIAI_TEST_QNN_O.
func TestAttentionSpeed(t *testing.T) {
	b := backend(t)
	sh := paged.Shape{Heads: 16, KVHeads: 4, HeadDim: 128}
	for _, c := range splitList(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_ATTN"), "8x8192,128x8192")) {
		var rows, chunk int
		fmt.Sscanf(c, "%dx%d", &rows, &chunk)
		path := filepath.Join(t.TempDir(), "attn.mlpackage")
		if _, _, err := paged.Write(path, sh, cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_FORM"), "grouped"), rows, chunk, ""); err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Fatal(err)
		}
		fin := time.Since(start)
		if err := m.Run(); err != nil {
			t.Fatal(err)
		}
		const runs = 20
		start = time.Now()
		for range runs {
			if err := m.Run(); err != nil {
				t.Fatal(err)
			}
		}
		per := time.Since(start) / runs
		flop := 2.0 * 2 * float64(sh.Heads*rows*chunk*sh.HeadDim)
		t.Logf("%3d rows over %5d keys: %8v a call, %6.1f GFLOP/s, ops %v (build %v)", rows, chunk, per, flop/per.Seconds()/1e9, m.Program.Ops, fin.Round(time.Millisecond))
		m.Close()
	}
}

func splitList(s string) []string {
	var out []string
	for _, x := range []rune(s) {
		_ = x
	}
	start := 0
	for i := 0; i <= len(s); i++ {
		if i == len(s) || s[i] == ',' {
			if i > start {
				out = append(out, s[start:i])
			}
			start = i + 1
		}
	}
	return out
}

var _ = strconv.Itoa
