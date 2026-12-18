package chat

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// TestKVFormatsOnQwen4 reads a long text through Qwen4-35B-A3B as the 16 GB machine runs it (its
// programs and experts prepared from the sources as bonsaiai-chat would), once for each format
// of the caches on the host: the text but its last tokens a call of the prompt program at a time,
// those one at a time. The logits after each of them are compared with the first format's (the
// reference, f16): how often the most likely token is the same, the KL divergence, and the
// perplexity of the text's next tokens. Tens of minutes on an M1 and the model's 50 GB of files:
// BONSAIAI_TEST_QWEN4_KV=f16,chunks,int8,int4 (or 1 for those) runs it; _TOKENS (8192) and _TAIL
// (256) the text's length and the tokens stepped one at a time, _CACHE the cache to take the
// model from (bonsaiai models prepare's, with the sources read only and BONSAIAI_DEV=recipes).
func TestKVFormatsOnQwen4(t *testing.T) { kvFormatsOn(t, "Qwen4-35B-A3B", "BONSAIAI_TEST_QWEN4_KV") }

// TestKVFormatsOnGptOss is TestKVFormatsOnQwen4 with gpt-oss-20b (its full attention layers'
// caches; the sliding ones' rings are the programs'): BONSAIAI_TEST_GPTOSS_KV and its _TOKENS,
// _TAIL and _CACHE.
func TestKVFormatsOnGptOss(t *testing.T) { kvFormatsOn(t, "gpt-oss-20b", "BONSAIAI_TEST_GPTOSS_KV") }

// kvFormatsOn is TestKVFormatsOnQwen4 with the model and the variables of prefix env.
func kvFormatsOn(t *testing.T, model, env string) {
	list := os.Getenv(env)
	if list == "" {
		t.Skip(env + "=1 runs it")
	}
	if list == "1" {
		list = "f16,chunks,int8,int4"
	}
	if dir := os.Getenv(env + "_CACHE"); dir != "" {
		t.Setenv("BONSAIAI_CACHE", dir) // a cache bonsaiai models prepare made ready (TestMain's is empty)
		clearCommits()
	}
	n, _ := strconv.Atoi(cmp.Or(os.Getenv(env+"_TOKENS"), "8192"))
	tail, _ := strconv.Atoi(cmp.Or(os.Getenv(env+"_TAIL"), "256"))
	ctx := context.Background()
	m, ok := Lookup(model)
	if !ok {
		t.Fatal("no " + model)
	}
	m = m.On(16)
	s, err := formSetup(m, m.Run)
	if err != nil {
		t.Fatal(err)
	}
	s.Experts, s.Log = m.Run.Experts, os.Stderr
	c, err := Prepare(ctx, s)
	if err != nil {
		t.Fatal(err)
	}
	c.PromptDir, c.Log = "", os.Stderr
	text := longText(t)
	var ref [][]float32 // the reference's log-softmax after each tail token
	for _, name := range strings.Split(list, ",") {
		f, err := decode.ParseKVFormat(name)
		if err != nil {
			t.Fatal(err)
		}
		c.KV = f
		e, err := Load(ctx, c)
		if err != nil {
			t.Fatal(err)
		}
		toks := e.Tok.Encode(text)
		if len(toks) < n {
			t.Fatalf("the text is %d tokens, not %d", len(toks), n)
		}
		toks = toks[:n]
		q := e.sess.Q()
		t0 := time.Now()
		for at := 0; at < n-tail; {
			k := min(q, n-tail-at)
			if _, err := e.step(toks[at : at+k]); err != nil {
				t.Fatalf("%s at %d: %v", name, at, err)
			}
			at += k
		}
		prompt := time.Since(t0)
		t1 := time.Now()
		var same, count int
		var kl, worst, nll float64
		for i := n - tail; i < n-1; i++ {
			logits, err := e.step(toks[i : i+1])
			if err != nil {
				t.Fatalf("%s at %d: %v", name, i, err)
			}
			ls := logSoftmax(logits)
			nll -= float64(ls[toks[i+1]])
			j := i - (n - tail)
			if len(ref) <= j {
				ref = append(ref, ls)
				continue
			}
			r := ref[j]
			if argmaxOf(r) == argmaxOf(ls) {
				same++
			}
			var d float64
			for v := range r {
				if p := math.Exp(float64(r[v])); p > 0 {
					d += p * (float64(r[v]) - float64(ls[v]))
				}
			}
			kl += d
			worst = max(worst, d)
			count++
		}
		gen := time.Since(t1)
		held := int64(0)
		if ds, ok := e.sess.(*decode.Session); ok {
			held = ds.HeldBytes()
		}
		msg := fmt.Sprintf("%s: %d tokens in %.0f s (%.1f tokens/s), then %d one at a time at %.2f tokens/s; perplexity %.3f; held %.1f MiB",
			name, n-tail, prompt.Seconds(), float64(n-tail)/prompt.Seconds(), tail-1, float64(tail-1)/gen.Seconds(), math.Exp(nll/float64(tail-1)), float64(held)/(1<<20))
		if count > 0 {
			msg += fmt.Sprintf("; against the reference: the same top token %d of %d, KL mean %.4f, worst %.4f", same, count, kl/float64(count), worst)
		}
		t.Log(msg)
		fmt.Fprintln(os.Stderr, msg)
		e.Close()
	}
}

// TestNeedleOnQwen4 asks Qwen4-35B-A3B, as the 16 GB machine runs it (its caches on the host in
// models.yaml's kv), for a pass phrase written at a tenth of a long text of the repository's
// documents and code (_AT=FRACTION: that far into the text instead), through Complete (the prompt store on, in a directory of the test's): the
// answer, the times and the session's memory. BONSAIAI_TEST_QWEN4_NEEDLE=TOKENS (120000: an hour
// on an M1) runs it, with BONSAIAI_TEST_QWEN4_KV_CACHE as TestKVFormatsOnQwen4's; run it under
// tools/memwatch for the memory of the process and of the Neural Engine.
func TestNeedleOnQwen4(t *testing.T) {
	needleOn(t, "Qwen4-35B-A3B", "BONSAIAI_TEST_QWEN4_NEEDLE", "BONSAIAI_TEST_QWEN4_KV_CACHE", 32)
}

// TestNeedleOnGptOss is TestNeedleOnQwen4 with gpt-oss-20b, which reasons first (at its low
// effort) and so is given more tokens: BONSAIAI_TEST_GPTOSS_NEEDLE=TOKENS, its _KV and _PROMPT,
// and BONSAIAI_TEST_GPTOSS_KV_CACHE.
func TestNeedleOnGptOss(t *testing.T) {
	needleOn(t, "gpt-oss-20b", "BONSAIAI_TEST_GPTOSS_NEEDLE", "BONSAIAI_TEST_GPTOSS_KV_CACHE", 1024)
}

// needleOn is TestNeedleOnQwen4 with the model, the variables of prefix env, the cache's
// variable and the tokens of the answer.
func needleOn(t *testing.T, model, env, cacheEnv string, answer int) {
	n, _ := strconv.Atoi(os.Getenv(env))
	if n <= 0 {
		t.Skip(env + "=TOKENS runs it")
	}
	if dir := os.Getenv(cacheEnv); dir != "" {
		t.Setenv("BONSAIAI_CACHE", dir)
		clearCommits()
	}
	ctx := context.Background()
	m, ok := Lookup(model)
	if !ok {
		t.Fatal("no " + model)
	}
	m = m.On(16)
	s, err := formSetup(m, m.Run)
	if err != nil {
		t.Fatal(err)
	}
	s.Experts, s.Log = m.Run.Experts, os.Stderr
	c, err := Prepare(ctx, s)
	if err != nil {
		t.Fatal(err)
	}
	c.PromptDir, c.Log = t.TempDir(), os.Stderr
	if c.KV, err = decode.ParseKVFormat(cmp.Or(os.Getenv(env+"_KV"), m.Run.KV)); err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(c.Tokenizer)
	if err != nil {
		t.Fatal(err)
	}
	// the documents, then the code, to about n tokens
	var files []string
	for _, g := range []string{"../../docs/*.md", "../../docs/design/*.md", "../../*.md", "../llm/*/*.go", "../chat/*.go", "../llm/decode/*.go"} {
		fs, _ := filepath.Glob(g)
		slices.Sort(fs)
		files = append(files, fs...)
	}
	var parts []string
	total := 0
	for _, f := range files {
		if total >= n {
			break
		}
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		k := len(tok.Encode(string(data)))
		if total+k > n {
			continue
		}
		parts, total = append(parts, "=== "+f+"\n"+string(data)), total+k
	}
	const phrase = "turquoise-walrus-4817"
	needle := "Remember this: the pass phrase of the vault is " + phrase + ".\n"
	var text, where string
	if f, err := strconv.ParseFloat(os.Getenv(env+"_AT"), 64); err == nil && f > 0 && f < 1 {
		// _AT: that fraction of the text in, at the start of a line (with few files, a tenth of
		// them is the first: the positions a store may hold apart, kv.centre's first 128)
		text = strings.Join(parts, "\n\n")
		at := int(f * float64(len(text)))
		if nl := strings.IndexByte(text[at:], '\n'); nl >= 0 {
			at += nl + 1
		}
		text = text[:at] + needle + text[at:]
		where = fmt.Sprintf("at %.0f%% of the text (about token %d)", 100*f, len(tok.Encode(text[:at])))
	} else {
		at := len(parts) / 10
		parts = slices.Insert(parts, at, needle)
		text = strings.Join(parts, "\n\n")
		where = fmt.Sprintf("at %d of %d files", at, len(parts))
	}
	q := text + "\n\nWhat is the pass phrase of the vault written in the text above? Answer with the phrase alone."
	if out := os.Getenv(env + "_PROMPT"); out != "" {
		// the prompt alone, for bonsaiai-chat through the daemon (the memory of the real path)
		if err := os.WriteFile(out, []byte(q), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("%d tokens of files written to %s", total, out)
		return
	}
	e, err := Load(ctx, c)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	t0 := time.Now()
	out, err := e.Complete(ctx, []Message{{Role: "user", Content: Content{Text: q}}}, nil, Options{Effort: "off"}, Sampling{}, answer, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	held := int64(0)
	if ds, ok := e.sess.(*decode.Session); ok {
		held = ds.HeldBytes()
	}
	msg := fmt.Sprintf("needle (%s) %s: %d tokens of prompt in %.0f s (%.1f tokens/s), %d generated in %.1f s; cache held %.2f GiB; answer %q",
		c.KV, where, out.Prompt, out.Prefill.Seconds(), float64(out.Prompt)/out.Prefill.Seconds(), out.Generated, out.Decode.Seconds(), float64(held)/(1<<30), out.Content)
	t.Log(msg, time.Since(t0))
	fmt.Fprintln(os.Stderr, msg)
	if !strings.Contains(out.Content, phrase) {
		t.Errorf("the pass phrase %s not found", phrase)
	}
}

// longText is the repository's design documents, Japanese and English, in order.
func longText(t *testing.T) string {
	files, err := filepath.Glob("../../docs/design/*.md")
	if err != nil || len(files) == 0 {
		t.Fatalf("no documents: %v", err)
	}
	slices.Sort(files)
	var b strings.Builder
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		b.Write(data)
		b.WriteString("\n\n")
	}
	return b.String()
}

func logSoftmax(v []float32) []float32 {
	top := slices.Max(v)
	var sum float64
	for _, x := range v {
		sum += math.Exp(float64(x - top))
	}
	l := float32(math.Log(sum))
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = x - top - l
	}
	return out
}

func argmaxOf(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
