package chat

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

// TestWeightFormatsOnQwen4 reads a text through Qwen4-35B-A3B as the 16 GB machine runs it, once
// for each weight format of its Neural Engine programs (the parts between the host's experts:
// the token mixers, the shared expert, the routers; the output layer keeps the recipe's), as
// TestKVFormatsOnQwen4 does for the caches: the text but its last tokens a call of the prompt
// program at a time, those one at a time, the logits after each compared with the first
// format's (the reference). A format other than the recipe's converts the programs anew from the
// derived checkpoint (tens of minutes each and its 23 GB). BONSAIAI_TEST_QWEN4_FORMATS=lut8,lut6,lut4
// runs it; _TOKENS (2048) and _TAIL (256) as TestKVFormatsOnQwen4's; BONSAIAI_TEST_QWEN4_KV_CACHE
// the cache to take the model from.
func TestWeightFormatsOnQwen4(t *testing.T) {
	list := os.Getenv("BONSAIAI_TEST_QWEN4_FORMATS")
	if list == "" {
		t.Skip("BONSAIAI_TEST_QWEN4_FORMATS=lut8,lut6,lut4 runs it")
	}
	if dir := os.Getenv("BONSAIAI_TEST_QWEN4_KV_CACHE"); dir != "" {
		t.Setenv("BONSAIAI_CACHE", dir)
		clearCommits()
	}
	n, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QWEN4_FORMATS_TOKENS"), "2048"))
	tail, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QWEN4_FORMATS_TAIL"), "256"))
	ctx := context.Background()
	m, ok := Lookup("Qwen4-35B-A3B")
	if !ok {
		t.Fatal("no Qwen4-35B-A3B")
	}
	m = m.On(16)
	text := longText(t)
	var ref [][]float32
	for _, format := range strings.Split(list, ",") {
		s, err := formSetup(m, m.Run)
		if err != nil {
			t.Fatal(err)
		}
		s.Format = format
		s.Experts, s.Log = m.Run.Experts, os.Stderr
		c, err := Prepare(ctx, s)
		if err != nil {
			t.Fatalf("%s: %v", format, err)
		}
		c.PromptDir, c.Log = "", os.Stderr
		e, err := Load(ctx, c)
		if err != nil {
			t.Fatalf("%s: %v", format, err)
		}
		toks := e.Tok.Encode(text)[:n]
		q := e.sess.Q()
		t0 := time.Now()
		for at := 0; at < n-tail; {
			k := min(q, n-tail-at)
			if _, err := e.step(toks[at : at+k]); err != nil {
				t.Fatalf("%s at %d: %v", format, at, err)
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
				t.Fatalf("%s at %d: %v", format, i, err)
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
		msg := fmt.Sprintf("%s: %d tokens in %.0f s (%.1f tokens/s), then %d one at a time at %.2f tokens/s; perplexity %.3f",
			format, n-tail, prompt.Seconds(), float64(n-tail)/prompt.Seconds(), tail-1, float64(tail-1)/gen.Seconds(), math.Exp(nll/float64(tail-1)))
		if count > 0 {
			msg += fmt.Sprintf("; against %s: the same top token %d of %d, KL mean %.4f, worst %.4f", strings.Split(list, ",")[0], same, count, kl/float64(count), worst)
		}
		t.Log(msg)
		fmt.Fprintln(os.Stderr, msg)
		e.Close()
	}
}
