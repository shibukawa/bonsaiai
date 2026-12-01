//go:build arm64

package qnnlower_test

import (
	"cmp"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	_ "github.com/shibukawa/bonsaiai/internal/llm/archs"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// klStats is KL(ref ‖ q) over positions, with the top-1 agreement.
type klStats struct {
	kl  []float64
	top int
}

func (s klStats) String() string {
	k := slices.Clone(s.kl)
	slices.Sort(k)
	var sum float64
	for _, v := range k {
		sum += v
	}
	n := len(k)
	return fmt.Sprintf("KL mean %.4f median %.4f p95 %.4f, top-1 %d/%d (%.1f %%)", sum/float64(n), k[n/2], k[n*95/100], s.top, n, 100*float64(s.top)/float64(n))
}

// kl is KL(p ‖ q) of two rows of logits, in float64.
func kl(p, q []float32) float64 {
	lse := func(x []float32) float64 {
		m := float64(x[0])
		for _, v := range x {
			m = math.Max(m, float64(v))
		}
		var s float64
		for _, v := range x {
			s += math.Exp(float64(v) - m)
		}
		return m + math.Log(s)
	}
	lp, lq := lse(p), lse(q)
	var d float64
	for i := range p {
		a := float64(p[i]) - lp
		d += math.Exp(a) * (a - (float64(q[i]) - lq))
	}
	return d
}

// A whitelisted causal model (BONSAIAI_TEST_QNN_DIR) read one token a call over the first
// BONSAIAI_TEST_QNN_N (256) tokens of each text (BONSAIAI_TEST_QNN_TEXTS, comma separated;
// testdata/texts/readme.md and GPL-3), in fp16 and in each weight format of
// BONSAIAI_TEST_QNN_FORMATS (int8,int4; FORMAT+SUBSTRING=FORMAT sets one weight's, FORMAT@PARAM=VALUE adds an llm.Options param, e.g.
// int4@rotate=1), all on the HTP: KL(fp16 ‖ format) and the top-1 agreement, and the time of a
// call. BONSAIAI_TEST_QNN_BOS=1 starts each text with the config's bos_token_id.
func TestQuantKL(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_QNN_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_QNN_DIR not set")
	}
	b := backend(t)
	n, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_N"), "256"))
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
	var bos []int32
	if os.Getenv("BONSAIAI_TEST_QNN_BOS") != "" {
		raw, _ := os.ReadFile(filepath.Join(dir, "config.json"))
		var c struct {
			BOS *int32 `json:"bos_token_id"`
		}
		if json.Unmarshal(raw, &c) == nil && c.BOS != nil {
			bos = []int32{*c.BOS}
		}
	}
	repo := filepath.Join("..", "..", "..", "testdata", "texts")
	texts := strings.Split(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_TEXTS"), filepath.Join(repo, "readme.md")+","+filepath.Join(repo, "GPL-3")), ",")
	var seqs [][]int32
	for _, p := range texts {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		ids := append(slices.Clone(bos), tok.Encode(string(raw))...)
		seqs = append(seqs, ids[:min(n, len(ids))])
	}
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
	// logits runs every text through a program of the format and returns the logits a position
	run := func(format string) ([][][]float32, time.Duration) {
		f, params, _ := strings.Cut(format, "@")
		f, forParts, _ := strings.Cut(f, "+") // FORMAT+SUBSTRING=FORMAT+...: Options.FormatFor
		opts := llm.Options{Seq: 1, Cache: n + 8, Format: f, Params: map[string]string{}}
		if forParts != "" {
			opts.FormatFor = strings.Split(forParts, "+")
		}
		for _, kv := range strings.Split(params, "@") {
			if k, v, ok := strings.Cut(kv, "="); ok {
				opts.Params[k] = v
			}
		}
		out := filepath.Join(t.TempDir(), "m.mlpackage")
		path, err := llm.Convert(a, mdl, w, out, "none", 0, opts, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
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
				ls = append(ls, slices.Clone(l))
			}
			all = append(all, ls)
		}
		return all, el / time.Duration(steps)
	}
	ref, per := run("fp16")
	t.Logf("%s fp16: %v a call", a.Name, per)
	for _, f := range strings.Split(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_FORMATS"), "int8,int4"), ",") {
		got, per := run(f)
		for i := range seqs {
			var st klStats
			for p := range got[i] {
				st.kl = append(st.kl, kl(ref[i][p], got[i][p]))
				if argmax(ref[i][p]) == argmax(got[i][p]) {
					st.top++
				}
			}
			t.Logf("%s %-14s %-10s %v, %v a call", a.Name, f, filepath.Base(texts[i]), st, per)
		}
	}
}
