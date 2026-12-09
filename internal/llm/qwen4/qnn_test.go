//go:build windows && arm64

package qwen4

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	_ "github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/calib"
	llmchain "github.com/shibukawa/bonsaiai/internal/llm/chain"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
)

// TestQNNPaged on the Hexagon NPU (BONSAIAI_TEST_NPU): the tiny model's checkpoint derived as the
// release's is (its experts in MXFP4), converted for qnn as bonsaiai-chat converts it (split at
// its attention and at its experts, a program of 4 tokens a call and one of 1 sharing the host's
// cache, llm.ConvertRoutedGraph), runs through internal/llm/chain with the n-gram rows after each
// token's embedding and gives the next tokens of the model on the CPU's float32 with the same
// experts (calib.RoutedCPU, its programs not split at the attention, their indexer inside), 48
// tokens: past the dense context the host's indexer (llm.Indexed) chooses the keys.
func TestQNNPaged(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_NPU") == "" {
		t.Skip("BONSAIAI_TEST_NPU not set")
	}
	ctx := context.Background()
	dev, _, err := llm.OpenDevice(ctx, llm.BackendQNN, "")
	if err != nil {
		t.Skip(err)
	}
	defer dev.Close()
	// the Gated DeltaNet's heads of 128 as Qwen4-35B-A3B's: the HTP norms heads of 4 wrong
	// over several rows (qnnlower's TestHeadNormAfterTranspose)
	raw := strings.NewReplacer(`"linear_key_head_dim": 4`, `"linear_key_head_dim": 128`, `"linear_value_head_dim": 4`, `"linear_value_head_dim": 128`,
		`"linear_num_key_heads": 8`, `"linear_num_key_heads": 2`, `"linear_num_value_heads": 16`, `"linear_num_value_heads": 4`).Replace(tinyJSON)
	src, c := writeRelease(t, []byte(raw))
	cp := filepath.Join(t.TempDir(), "derived")
	if err := DeriveMXFP4(qwen35.DirSource(src), "test", cp, io.Discard); err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(cp, "model.safetensors.index.json"), Arch)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	const cache = 64 // past the dense context (35): the host's indexer chooses the keys
	dir := t.TempDir()
	if d := os.Getenv("BONSAIAI_TEST_QNN_KEEP"); d != "" {
		dir = d
	}
	var paths []string
	for _, q := range []int{4, 1} {
		opts := llm.Options{Seq: q, Cache: cache, Paged: 8, Format: "fp16", Backend: llm.BackendQNN}
		var log bytes.Buffer
		path, err := llm.Convert(Arch, c, w, filepath.Join(dir, fmt.Sprintf("m-q%d.mlpackage", q)), "none", 0, opts, &log)
		if err != nil {
			t.Fatalf("%v\n%s", err, log.String())
		}
		paths = append(paths, path)
	}
	man, err := llm.ReadManifest(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	ch, err := llmchain.Open(ctx, dev, paths[0])
	if err != nil {
		t.Fatal(err)
	}
	defer ch.Close()
	s, err := decode.New(ch.Program(ctx), c)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	g, err := ch.Share(ctx, dev, paths[1])
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if err := s.Add(g.Program(ctx)); err != nil {
		t.Fatal(err)
	}
	cpu, done, err := calib.RoutedCPU(c, w, llm.Options{Format: "fp16", Params: map[string]string{}}, man.Experts.Host, cache)
	if err != nil {
		t.Fatal(err)
	}
	defer done()
	r, err := decode.New(cpu, c)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	ids := make([]int32, 48)
	for i := range ids {
		ids[i] = int32((i*7 + 3) % c.VocabSize)
	}
	x, ngram := inputs16(t, c, w, ids)
	d, pe := c.HiddenSize, c.PLEEmbedDim
	row := func(i int) []float32 {
		return append(append([]float32(nil), x[i*d:(i+1)*d]...), ngram[i*pe:(i+1)*pe]...)
	}
	var want [][]float32
	for i := range ids {
		l, err := r.Step([][]float32{row(i)})
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, append([]float32(nil), l...))
	}
	// the same with each part opened for its run alone (calib.Reopen: a large model's
	// calibration, whose parts' weights do not fit in memory together)
	calib.Reopen = true
	lean, leanDone, err := calib.RoutedCPU(c, w, llm.Options{Format: "fp16", Params: map[string]string{}}, man.Experts.Host, cache)
	calib.Reopen = false
	if err != nil {
		t.Fatal(err)
	}
	defer leanDone()
	lr, err := decode.New(lean, c)
	if err != nil {
		t.Fatal(err)
	}
	defer lr.Close()
	for i := range 8 {
		l, err := lr.Step([][]float32{row(i)})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(l, want[i]) {
			t.Fatalf("position %d: the parts opened for each run give other logits", i+1)
		}
	}
	argmax := func(v []float32) int {
		best := 0
		for i, x := range v {
			if x > v[best] {
				best = i
			}
		}
		return best
	}
	worst, past, wrong := 0.0, 0.0, 0
	for pos := 0; pos < len(ids); {
		v := min(4, len(ids)-pos)
		if pos >= 8 {
			v = 1
		}
		var step [][]float32
		for i := range v {
			step = append(step, row(pos+i))
		}
		logits, err := s.Step(step)
		if err != nil {
			t.Fatal(err)
		}
		pos += v
		e := relErr32(logits, want[pos-1])
		t.Logf("position %d: relative error %.2g", pos, e)
		if a, b := argmax(logits), argmax(want[pos-1]); a != b {
			wrong++
			t.Logf("position %d: next token %d, %d on the CPU", pos, a, b)
		}
		if pos <= c.DenseContext() {
			worst = math.Max(worst, e)
		} else {
			past = math.Max(past, e)
		}
	}
	// up to the dense context 0.6 % at most (2026-12-08, a Snapdragon X2 Plus). Past it the
	// indexer chooses its groups from the HTP's fp16 keys, and the synthetic model's scores of
	// some groups are close: another choice there, up to 10 % (the same programs on the CPU's
	// float32 are the reference's to 3.5e-5, TestPagedSteps); the next tokens the same
	if wrong > 0 || !(worst <= 2e-2) || !(past <= 0.15) {
		t.Errorf("worst relative error %g, past the dense context %g, %d next tokens differ", worst, past, wrong)
	}
	t.Logf("worst relative error %.2g, past the dense context %.2g", worst, past)
}

func relErr32(got, want []float32) float64 {
	var num, den float64
	for i := range want {
		d := float64(got[i] - want[i])
		num += d * d
		den += float64(want[i]) * float64(want[i])
	}
	return math.Sqrt(num / den)
}
