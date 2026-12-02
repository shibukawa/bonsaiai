//go:build arm64

package qnnlower_test

import (
	"cmp"
	"context"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/calib"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// TestA16KL measures the 16 bit activations' integer path on a whitelisted model
// (BONSAIAI_TEST_QNN_DIR): the linears' ranges are measured on the CPU as a conversion does
// (internal/llm/calib) and put in the int8 program, which is compared with fp16 over the texts
// (BONSAIAI_TEST_QNN_TEXTS) as TestQuantKL does; BONSAIAI_TEST_QNN_MODES=a16,f16 runs the int8
// program with the ranges and without.
func TestA16KL(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_QNN_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_QNN_DIR not set")
	}
	b := backend(t)
	n, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_N"), "128"))
	a, mdl, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	cfg := mdl.(llm.Cached)
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors"), a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	repo := filepath.Join("..", "..", "..", "testdata", "texts")
	read := func(list string) [][]int32 {
		var seqs [][]int32
		for _, p := range strings.Split(list, ",") {
			raw, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			ids := tok.Encode(string(raw))
			seqs = append(seqs, ids[:min(n, len(ids))])
		}
		return seqs
	}
	texts := strings.Split(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_TEXTS"), filepath.Join(repo, "readme.md")+","+filepath.Join(repo, "GPL-3")), ",")
	seqs := read(strings.Join(texts, ","))
	rows := map[int32][]float32{}
	row := func(id int32) []float32 {
		if r, ok := rows[id]; ok {
			return r
		}
		r, err := llm.TokenRow(w, mdl, id)
		if err != nil {
			t.Fatal(err)
		}
		rows[id] = r
		return r
	}
	var formatFor []string // BONSAIAI_TEST_QNN_FORMATFOR=SUBSTRING=FORMAT,... for the int8 program
	if v := os.Getenv("BONSAIAI_TEST_QNN_FORMATFOR"); v != "" {
		formatFor = strings.Split(v, ",")
	}
	convert := func(format string) string {
		opts := llm.Options{Seq: 1, Cache: n + 8, Format: format, Params: map[string]string{}}
		if format != "fp16" {
			opts.FormatFor = formatFor
		}
		out := filepath.Join(t.TempDir(), "m.mlpackage")
		path, err := llm.Convert(a, mdl, w, out, "none", 0, opts, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		return path
	}
	// run reads seqs through the program at path; each step's outputs go to see
	run := func(path string, seqs [][]int32, see func(out map[string][]byte)) ([][][]float32, time.Duration) {
		m, err := qnnlower.OpenPackage(b, path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		var all [][][]float32
		var el time.Duration
		steps := 0
		for _, ids := range seqs {
			s, err := decode.New(decodeProgram(m), cfg)
			if err != nil {
				t.Fatal(err)
			}
			var ls [][]float32
			for _, id := range ids {
				start := time.Now()
				l, err := s.Step([][]float32{row(id)})
				if err != nil {
					t.Fatal(err)
				}
				el += time.Since(start)
				steps++
				if see != nil {
					see(m.Out())
				}
				ls = append(ls, slices.Clone(l))
			}
			all = append(all, ls)
		}
		return all, el / time.Duration(steps)
	}
	fp16 := convert("fp16")
	int8p := convert("int8")
	cseqs, err := calib.Seqs(tok, 256)
	if err != nil {
		t.Fatal(err)
	}
	ranges, err := calib.Measure(context.Background(), mdl, w, llm.Options{Format: "int8", FormatFor: formatFor, Params: map[string]string{}}, cseqs, 2, os.Stderr)
	if err != nil {
		t.Fatal(err)
	}
	ref, per := run(fp16, seqs, nil)
	t.Logf("%s fp16: %v a call", a.Name, per)
	for _, mode := range strings.Split(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_MODES"), "a16,f16"), ",") {
		os.Remove(filepath.Join(int8p, calib.File))
		if mode == "a16" {
			if err := calib.Write(ranges, int8p); err != nil {
				t.Fatal(err)
			}
		}
		got, per := run(int8p, seqs, nil)
		for i := range seqs {
			var st klStats
			for p := range got[i] {
				st.kl = append(st.kl, kl(ref[i][p], got[i][p]))
				if argmax(ref[i][p]) == argmax(got[i][p]) {
					st.top++
				}
			}
			t.Logf("%s int8 %-4s %-10s %v, %v a call", a.Name, mode, filepath.Base(texts[i]), st, per)
		}
	}
}
