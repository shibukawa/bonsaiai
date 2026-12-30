package ggmldec

import (
	"context"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// TestQwen4WriteDense writes BONSAIAI_TEST_QWEN4_GGUF again into QWEN4_DENSE_OUT (a folder) with
// its large dense matrices (QWEN4_DENSE_RE) turned from Q8_0 into Q4_0 and the head into Q6_K,
// weighed by unsloth's importance matrix: fewer bytes a token, as MobiInfer's Q2_K tier
// (docs/design/qualcomm-hexagon.md). The file is read through a local HTTP server.
func TestQwen4WriteDense(t *testing.T) {
	src, out := os.Getenv("BONSAIAI_TEST_QWEN4_GGUF"), os.Getenv("QWEN4_DENSE_OUT")
	if src == "" || out == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_QWEN4_GGUF, QWEN4_DENSE_OUT or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	re := regexp.MustCompile(cmpOr(os.Getenv("QWEN4_DENSE_RE"),
		`^blk\.\d+\.(attn_qkv_gate|ssm_out|attn_q|attn_k|attn_v|attn_output|ffn_(gate|up|down)_shexp)\.weight$`))
	head := cmpOr(os.Getenv("QWEN4_DENSE_HEAD"), "q6_k")
	ctx := context.Background()
	im, err := fetchImatrix(ctx, Qwen4GGUFBase+"/imatrix_unsloth.gguf_file")
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.FileServer(http.Dir(filepath.Dir(src))))
	defer srv.Close()
	var n4, n6 int
	to := func(name string, typ uint32, dims []uint64) uint32 {
		switch {
		case typ != 8 || len(dims) != 2:
		case re.MatchString(name) && dims[0]%32 == 0:
			n4++
			return uint32(ggml.Q4_0)
		case name == "output.weight" && head == "q6_k" && dims[0]%256 == 0:
			n6++
			return 14
		}
		return typ
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	if err := mixGGUF(ctx, l, []string{srv.URL + "/" + filepath.Base(src)}, filepath.Join(out, "model.gguf"), to, im); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(filepath.Dir(src), "tokenizer.tok"))
	if err == nil {
		err = os.WriteFile(filepath.Join(out, "tokenizer.tok"), b, 0o644)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d matrices in Q4_0, %d in Q6_K, in %v", n4, n6, time.Since(t0).Round(time.Second))
}

// TestQwen4Compare: BONSAIAI_TEST_QWEN4_GGUF generates QWEN4_GEN (128) tokens greedily, and
// QWEN4_GGUF_B reads the same: its mean KL against the first and its top-1 agreement.
func TestQwen4Compare(t *testing.T) {
	a, b, tokPath := os.Getenv("BONSAIAI_TEST_QWEN4_GGUF"), os.Getenv("QWEN4_GGUF_B"), os.Getenv("BONSAIAI_TEST_QWEN4_TOKENIZER")
	if a == "" || b == "" || tokPath == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_QWEN4_GGUF, QWEN4_GGUF_B, BONSAIAI_TEST_QWEN4_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	d, err := l.DeviceByName("HTP0")
	if err != nil {
		t.Fatal(err)
	}
	be, err := l.Open(d)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close(be)
	gen := envInt("QWEN4_GEN", 128)
	msg := cmpOr(os.Getenv("QWEN4_PROMPT_TEXT"), "特殊相対性理論の時間の遅れを、光時計の思考実験で説明してください。")
	prompt := tok.Encode(qwen4Prompt(msg))
	run := func(path string, seq []int32) ([]int32, [][]float32) {
		m, err := OpenQwen4(l, be, path, 4096)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		t.Logf("%s: %s; %d layers on the CPU", filepath.Base(filepath.Dir(path)), m.Placement, m.CPULayers)
		lg, err := m.Forward(prompt, false)
		if err != nil {
			t.Fatal(err)
		}
		out := [][]float32{lg}
		t0 := time.Now()
		given := seq != nil
		for i := range gen {
			next := argmax(lg)
			if given {
				next = seq[i]
			} else {
				seq = append(seq, next)
			}
			if lg, err = m.Forward([]int32{next}, false); err != nil {
				t.Fatal(err)
			}
			out = append(out, lg)
		}
		t.Logf("%d tokens at %.1f tokens/s", gen, float64(gen)/time.Since(t0).Seconds())
		return seq, out
	}
	seq, ra := run(a, nil)
	t.Logf("text: %q", strings.ReplaceAll(tok.Decode(seq, false), "\n", " "))
	_, rb := run(b, seq)
	var kl float64
	agree := 0
	for i := range ra {
		kl += klDiv(ra[i], rb[i])
		if argmax(ra[i]) == argmax(rb[i]) {
			agree++
		}
	}
	kl /= float64(len(ra))
	t.Logf("B against A: mean KL %.4f, top-1 agree %d of %d", kl, agree, len(ra))
	if math.IsNaN(kl) {
		t.Fatal("NaN")
	}
}

// TestQwen4WriteMix writes Qwen4's GGUF from unsloth's Q8_0 file as WriteQwen4GGUF does, into
// QWEN4_MIX_OUT (a folder), with the experts of the layers QWEN4_MIX_Q2 matches (a regular
// expression of layer numbers) in Q2_K and the others in Q3_K, the large dense matrices in Q4_0
// and the head in Q6_K: so that every layer fits on the HTP (Qwen4HTPBytes). The tokenizer is
// BONSAIAI_TEST_QWEN4_TOKENIZER's.
func TestQwen4WriteMix(t *testing.T) {
	out, tokPath := os.Getenv("QWEN4_MIX_OUT"), os.Getenv("BONSAIAI_TEST_QWEN4_TOKENIZER")
	if out == "" || tokPath == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("QWEN4_MIX_OUT, BONSAIAI_TEST_QWEN4_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	q2 := regexp.MustCompile(cmpOr(os.Getenv("QWEN4_MIX_Q2"), `^(1[0-9]|2[0-5])$`))
	dense := regexp.MustCompile(`^blk\.\d+\.(attn_qkv_gate|ssm_out|attn_q|attn_k|attn_v|attn_output|ffn_(gate|up|down)_shexp)\.weight$`)
	exps := regexp.MustCompile(`^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$`)
	ctx := context.Background()
	im, err := fetchImatrix(ctx, Qwen4GGUFBase+"/imatrix_unsloth.gguf_file")
	if err != nil {
		t.Fatal(err)
	}
	counts := map[string]int{}
	to := func(name string, typ uint32, dims []uint64) uint32 {
		if typ != 8 || len(dims) < 2 {
			return typ
		}
		if m := exps.FindStringSubmatch(name); m != nil && dims[0]%256 == 0 {
			if q2.MatchString(m[1]) {
				counts["experts Q2_K"]++
				return uint32(ggml.Q2_K)
			}
			counts["experts Q3_K"]++
			return uint32(ggml.Q3_K)
		}
		if dense.MatchString(name) && dims[0]%32 == 0 && len(dims) == 2 {
			counts["dense Q4_0"]++
			return uint32(ggml.Q4_0)
		}
		if name == "output.weight" && dims[0]%256 == 0 {
			counts["head Q6_K"]++
			return 14
		}
		return typ
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	srcs := []string{Qwen4GGUFBase + "/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
		Qwen4GGUFBase + "/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"}
	t0 := time.Now()
	if err := mixGGUF(ctx, l, srcs, filepath.Join(out, "model.gguf"), to, im); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(tokPath)
	if err == nil {
		err = os.WriteFile(filepath.Join(out, "tokenizer.tok"), b, 0o644)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%v in %v", counts, time.Since(t0).Round(time.Second))
}
