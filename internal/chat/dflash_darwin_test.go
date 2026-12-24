package chat

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/mem"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// drafterPrompts are the prompts TestBlockDrafter generates for: Japanese, English and code.
var drafterPrompts = []string{
	"自転車のギアの仕組みを、中学生にわかるように説明してください。",
	"日本の四季それぞれの特徴と、季節ごとの代表的な行事を教えてください。",
	"Explain how a refrigerator keeps food cold, step by step.",
	"Write a short story about a lighthouse keeper who finds a message in a bottle.",
	"Write a Go function that parses a CSV file of name,age rows into a slice of structs, with error handling, and a test for it.",
	"Write a Python function that returns the n-th Fibonacci number using memoization, and explain its complexity.",
}

// TestBlockDrafter generates for the same prompts with the model BONSAIAI_TEST_DRAFTER names
// (LFM3-1.7B, gemma-4-E2B-it: a model whose recipe names a block drafter) as the 16 GB machine
// runs it, from the sources as bonsaiai-chat prepares it, greedy and without thinking, in turns
// of the modes BONSAIAI_TEST_DRAFTER_MODES lists (comma separated, each a run of all the prompts
// after a warm-up):
//
//   - q1: the programs of a token a call (--draft 1), no drafts
//   - lookup: the programs without the drafter (BONSAIAI_DEV=dflash=0), drafts from the prompt
//   - drafter: as the model runs by default: the drafter's blocks, the prompt's lookup on a long
//     match or while the gate holds the drafter back
//   - nogate: the drafter's blocks at every chance (BONSAIAI_DEV=dflash.gate=0)
//   - tapslookup: the drafter's programs (with its features), drafts from the prompt alone: what
//     the programs' own values change of the answer and of the lookup's drafts
//   - ties: no generation; with the drafter's programs, the logits after the prompt and the first
//     mode's tokens up to where each earlier run's first differ: whether the two tokens there
//     are a near tie of the model's (fp16 values of calls of other rows)
//
// It prints a line a prompt and mode: tokens/s, the drafts accepted, the calls, the time a call
// of the model and of the drafter, the chances the lookup took; and whether the tokens are the
// first mode's. BONSAIAI_TEST_DRAFTER_CACHE is the cache, BONSAIAI_TEST_DRAFTER_SOURCE (and
// _SOURCE_1) the sources (the test binary reaches none of its shell's), _HF=1 Hugging Face after
// them (the drafter's repository), _CHIP the chip it runs as (M3; none: no pinned exports, the
// build path), _TOKENS the tokens a prompt (150), _LONG a prompt of that many tokens of the docs
// after the others, _THINK=1 with thinking (a budget of 1024), _TEMP a temperature (top-p 0.95,
// repetition 1.05, a seed a prompt), _MEMORY the machine's memory in GB it runs as (16), _DRAFT
// the tokens a call checks in the modes with drafts (bonsaiai-chat's --draft, 8).
func TestBlockDrafter(t *testing.T) {
	name := os.Getenv("BONSAIAI_TEST_DRAFTER")
	if name == "" {
		t.Skip("BONSAIAI_TEST_DRAFTER=MODEL runs it")
	}
	list := cmp.Or(os.Getenv("BONSAIAI_TEST_DRAFTER_MODES"), "q1,lookup,drafter")
	if dir := os.Getenv("BONSAIAI_TEST_DRAFTER_CACHE"); dir != "" {
		t.Setenv("BONSAIAI_CACHE", dir)
		clearCommits()
	}
	drafterSources(t)
	n, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_DRAFTER_TOKENS"), "150"))
	// the machine's chip, which TestMain hides
	defer catalog.ActAsChip(cmp.Or(os.Getenv("BONSAIAI_TEST_DRAFTER_CHIP"), "M3"))()
	ctx := context.Background()
	m, ok := Lookup(name)
	if !ok {
		t.Fatalf("no %s", name)
	}
	gb, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_DRAFTER_MEMORY"), "16"))
	m = m.On(gb)
	think := os.Getenv("BONSAIAI_TEST_DRAFTER_THINK") == "1"
	temp, _ := strconv.ParseFloat(os.Getenv("BONSAIAI_TEST_DRAFTER_TEMP"), 64)
	dev := os.Getenv("BONSAIAI_DEV")
	with := func(v string) string { return strings.Trim(dev+","+v, ",") }
	ref := map[int][]int32{} // the first mode's tokens by prompt
	var runs []drafterRun
	for _, mode := range strings.Split(list, ",") {
		s, err := formSetup(m, m.Run)
		if err != nil {
			t.Fatal(err)
		}
		s.Log = os.Stderr
		if k, _ := strconv.Atoi(os.Getenv("BONSAIAI_TEST_DRAFTER_DRAFT")); k > 0 {
			s.Draft = k
		}
		switch mode {
		case "q1":
			t.Setenv("BONSAIAI_DEV", dev)
			s.Draft = 1
		case "lookup":
			t.Setenv("BONSAIAI_DEV", with("dflash=0"))
		case "drafter", "ties", "tapslookup":
			t.Setenv("BONSAIAI_DEV", dev)
		case "nogate":
			t.Setenv("BONSAIAI_DEV", with("dflash.gate=0"))
		default:
			t.Fatalf("mode %q: q1, lookup, drafter, nogate, tapslookup or ties", mode)
		}
		c, err := Prepare(ctx, s)
		if err != nil {
			t.Fatal(err)
		}
		c.PromptDir, c.Log = "", os.Stderr
		e, err := Load(ctx, c)
		if err != nil {
			t.Fatal(err)
		}
		switch mode {
		case "drafter", "nogate", "ties", "tapslookup":
			if e.dflash == nil && e.assist == nil {
				t.Fatalf("%s: no block drafter loaded (%s's recipe names none?)", mode, name)
			}
			switch mode {
			case "ties":
				e.drafter = nil
			case "tapslookup":
				e.drafter = LookupDraft
			}
		}
		// the prompt's tokens and the thinking limit of a request for it (none without thinking)
		var inside bool
		encode := func(p string) []int32 {
			o := Options{NoThink: true, Effort: "off"}
			if think {
				o = Options{}
			}
			prompt, in, err := e.Template.Render([]Message{{Role: "user", Content: Content{Text: p}}}, nil, o)
			if err != nil {
				t.Fatal(err)
			}
			inside = in
			return e.Tok.Encode(prompt)
		}
		prompts := drafterPrompts
		if k, _ := strconv.Atoi(os.Getenv("BONSAIAI_TEST_DRAFTER_LONG")); k > 0 {
			doc, err := os.ReadFile("../../docs/design/llm-engine.md")
			if err != nil {
				t.Fatal(err)
			}
			toks := e.Tok.Encode(string(doc))
			prompts = append(slices.Clone(prompts), e.Tok.Decode(toks[:min(k, len(toks))], false)+"\n\nSummarize the text above in five bullet points.")
		}
		if mode == "ties" {
			drafterTies(t, e, ref, runs, prompts, encode)
			e.Close()
			continue
		}
		run := func(i int, p string) (Stats, []int32, dflashStats) {
			var ds0 dflashStats
			if e.dflash != nil {
				ds0 = e.dflash.stats
			}
			if e.assist != nil {
				// the assistant's rounds as blocks, its steps as calls
				ds0 = dflashStats{Blocks: e.assist.stats.Rounds, Calls: e.assist.stats.Steps, Time: e.assist.stats.Time, Run: e.assist.stats.Time}
			}
			var gen []int32
			req := Request{Prompt: encode(p), MaxTokens: n, Sampling: Sampling{Temperature: 0, Repetition: 1}}
			if temp > 0 {
				// the same seed a prompt in every mode: what differs is the drafts, not the dice
				req.Sampling, req.Seed = Sampling{Temperature: temp, TopP: 0.95, Repetition: 1.05}, uint64(i+2)
			}
			if think {
				req.Think = e.ThinkLimit(1024, inside, false)
			}
			st, err := e.Generate(ctx, req, func(g []int32) (bool, error) {
				gen = slices.Clone(g)
				return false, nil
			})
			if err != nil {
				t.Fatalf("%s, prompt %d: %v", mode, i, err)
			}
			var dd dflashStats
			if e.assist != nil {
				a := e.assist.stats
				dd = dflashStats{Blocks: a.Rounds - ds0.Blocks, Calls: a.Steps - ds0.Calls, Time: a.Time - ds0.Time, Run: a.Time - ds0.Run}
			}
			if e.dflash != nil {
				dd = e.dflash.stats
				dd.Calls, dd.Blocks, dd.Time, dd.Run = dd.Calls-ds0.Calls, dd.Blocks-ds0.Blocks, dd.Time-ds0.Time, dd.Run-ds0.Run
				dd.Lookup, dd.Held = dd.Lookup-ds0.Lookup, dd.Held-ds0.Held
			}
			return st, gen, dd
		}
		run(-1, "こんにちは。") // warm-up: the programs come onto the Neural Engine at their first call
		if b, ok := mem.NPUWired(); ok {
			fmt.Fprintf(os.Stderr, "DRAFTER %s: the Neural Engine holds %.3f GiB after the warm-up\n", mode, float64(b)/(1<<30))
		}
		for i, p := range prompts {
			st, gen, dd := run(i, p)
			runs = append(runs, drafterRun{mode, i, gen})
			same := ""
			if r, ok := ref[i]; !ok {
				ref[i] = gen
			} else {
				k := 0
				for k < len(r) && k < len(gen) && r[k] == gen[k] {
					k++
				}
				same = fmt.Sprintf("; the same tokens as the first mode's: %d of %d", k, max(len(r), len(gen)))
			}
			calls := max(st.Calls, 1)
			dec := st.Decode.Seconds()
			msg := fmt.Sprintf("%s prompt %d: (prompt %d tokens in %.2f s) %d tokens in %.2f s, %.2f tokens/s; %d of %d drafts accepted in %d calls (%.2f tokens a call); a call %.1f ms of the model; drafter %d blocks %d calls %.1f ms a block (its program %.1f ms), the lookup's %d on a match and %d held back%s",
				mode, i, st.Prompt, st.Prefill.Seconds(), st.Generated, dec, float64(st.Generated)/dec, st.Accepted, st.Drafted, st.Calls, float64(st.Generated)/float64(calls),
				ms(st.Decode-dd.Time)/float64(calls), dd.Blocks, dd.Calls, ms(dd.Time)/float64(max(dd.Blocks, 1)), ms(dd.Run)/float64(max(dd.Blocks, 1)), dd.Lookup, dd.Held, same)
			if e.assist != nil {
				a := e.assist.stats
				msg += fmt.Sprintf(" [assistant so far: %d steps, a step's program %.2f ms, its pick %.2f ms, a round's copies %.2f ms]",
					a.Steps, ms(a.Run)/float64(max(a.Steps, 1)), ms(a.Pick)/float64(max(a.Steps, 1)), ms(a.Sync)/float64(max(a.Rounds, 1)))
			}
			t.Log(msg)
			fmt.Fprintln(os.Stderr, "DRAFTER", msg)
		}
		e.Close()
	}
}

// drafterRun is a run's tokens of a prompt.
type drafterRun struct {
	mode   string
	prompt int
	gen    []int32
}

// drafterTies prints, for each run whose tokens differ from the first mode's (ref), the model's
// logits after the prompt and ref's tokens up to the first difference (read by e, a prompt's
// call): the two tokens' logits and ranks, and the best two's margin. A near tie there is the
// fp16 values of the calls the runs made (one row, or a check's eight), not a drafter's.
func drafterTies(t *testing.T, e *Engine, ref map[int][]int32, runs []drafterRun, prompts []string, encode func(string) []int32) {
	for _, r := range runs {
		want := ref[r.prompt]
		k := 0
		for k < len(want) && k < len(r.gen) && want[k] == r.gen[k] {
			k++
		}
		if k == len(want) || k == len(r.gen) {
			continue
		}
		var st Stats
		logits, err := e.prefill(context.Background(), append(encode(prompts[r.prompt]), want[:k]...), &st)
		if err != nil {
			t.Fatal(err)
		}
		rank := func(id int32) int {
			n := 0
			for _, v := range logits {
				if v > logits[id] {
					n++
				}
			}
			return n + 1
		}
		top := 0
		for i, v := range logits {
			if v > logits[top] {
				top = i
			}
		}
		second := math.Inf(-1)
		for i, v := range logits {
			if i != top {
				second = math.Max(second, float64(v))
			}
		}
		fmt.Fprintf(os.Stderr, "DRAFTER tie %s prompt %d at %d: the first mode's %d (logit %.3f, rank %d), this run's %d (logit %.3f, rank %d); the best two %.3f apart\n",
			r.mode, r.prompt, k, want[k], logits[want[k]], rank(want[k]), r.gen[k], logits[r.gen[k]], rank(r.gen[k]), float64(logits[top])-second)
	}
}

// drafterSources gives the test binary, which reaches no source of its shell (store's
// testenv.go), the sources BONSAIAI_TEST_DRAFTER_SOURCE and _SOURCE_1 name (as
// BONSAIAI_MODEL_SOURCE and _SOURCE_1 take them), and no Hugging Face.
func drafterSources(t *testing.T) {
	t.Helper()
	for _, n := range []string{"", "_1", "_2"} {
		if v := os.Getenv("BONSAIAI_TEST_DRAFTER_SOURCE" + n); v != "" {
			t.Setenv(shared.SourceEnv+n, v)
		}
	}
	ss, _, err := shared.FromEnv()
	if err != nil {
		t.Fatal(err)
	}
	shared.SetSources(ss, os.Getenv("BONSAIAI_TEST_DRAFTER_HF") == "1")
	t.Cleanup(func() { shared.SetSources(nil, shared.HuggingFace()) })
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1e3 }
