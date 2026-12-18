// Command ironlm runs a language model exported by tools/amd/iron_export_lm.py on an AMD NPU
// through bonsaiai, and checks it against the logits the export recorded (check/).
//
//	go run ./tools/amd/ironlm DIR
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

type check struct {
	Prompt []int32 `json:"prompt"`
	Calls  []struct {
		Tokens int    `json:"tokens"`
		Logits string `json:"logits"`
		Top    int32  `json:"top"`
	} `json:"calls"`
}

func readF32(path string) []float32 {
	b, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func argmax(x []float32) int32 {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return int32(best)
}

// compare reports the cosine similarity and the largest difference relative to the
// reference's largest magnitude.
func compare(got, want []float32) (cos, rel float64) {
	var dot, ng, nw, worst, scale float64
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		dot += g * w
		ng += g * g
		nw += w * w
		worst = max(worst, math.Abs(g-w))
		scale = max(scale, math.Abs(w))
	}
	return dot / math.Sqrt(ng*nw), worst / scale
}

// seqNum is the step number in a buffer's name (gemv947 is 947), or a large number.
func seqNum(name string) int {
	i := len(name)
	for i > 0 && name[i-1] >= '0' && name[i-1] <= '9' {
		i--
	}
	n, err := strconv.Atoi(name[i:])
	if err != nil {
		return 1 << 30
	}
	return n
}

func main() {
	steps := flag.Int("steps", 16, "decode steps timed after the check")
	stepsOnly := flag.Bool("decode-only", false, "run the prompt one decode step at a time")
	nan := flag.Bool("nan", false, "after one decode step, list the buffers holding NaN")
	prompt := flag.String("prompt", "", "generate greedily after this user message (in -format's chat format); @FILE reads it from FILE")
	tokPath := flag.String("tokenizer", "", "tokenizer.json for -prompt")
	maxTokens := flag.Int("max", 200, "tokens to generate for -prompt")
	format := flag.String("format", "gemma4", "the chat format of -prompt (chat.TemplateFor's names: gemma4, qwen4moe, ...)")
	think := flag.Bool("think", false, "let -prompt's answer think first (a format that thinks)")
	verify := flag.Bool("verify", false, "check the version checking drafts (--verify) against decode steps, Keep after fewer rows, and time it")
	bench := flag.Bool("bench", false, "time a decode step against prompt calls of a few tokens (what checking drafts costs)")
	depth := flag.Bool("depth", false, "time a whole prompt chunk and a decode step at each chunk boundary up to the context (an amdxdna command is cut off after 2 s)")
	forced := flag.String("forced", "", "a text file: read its first -split tokens as a prompt, then feed the rest one decode step at a time, writing the logits after each to -logits (float32 rows)")
	split := flag.Int("split", 256, "tokens of -forced read as the prompt")
	logitsOut := flag.String("logits", "", "where -forced writes its logits")
	bos := flag.Int("bos", 2, "the token -forced puts before its text (Gemma 4's <bos> 2; PLaMo 3's 1)")
	record := flag.String("record", "", "write a check (check.json and the logits) into this directory from this export's own logits: a prompt of -record-tokens tokens of -text (tokenized with -tokenizer), then -record-calls greedy steps; another export's run on it compares the two")
	text := flag.String("text", "", "the text file -record reads its prompt from")
	recordTokens := flag.Int("record-tokens", 2600, "the prompt's tokens for -record")
	mtpDir := flag.String("mtp", "", "a prompt of -record-tokens tokens of -text, its next token, then the MTP layer on it: its row 0's logits and the ids into this directory (mtp.json), for tools/ref/ref_qwen4_mtp.py check-device")
	recordCalls := flag.Int("record-calls", 4, "the calls -record writes: the prompt's, then greedy decode steps")
	stateBF16 := flag.Bool("state-bf16", false, "marks' recurrent states in bf16 (iron.Model.StateBF16, the chat engine's under 48 GB)")
	flm := flag.Bool("flm", false, "decode steps on AMD FastFlowLM's overlay (the export's flm files, iron.Model.OpenFLM), as the chat engine runs them")
	rewind := flag.String("rewind", "", "a text file: check going back and the rows' export (iron.Model.ExportRows, ImportRows) on its first -split tokens: decode steps past them, one again at an earlier position, the rows put back after another prompt, a prompt resumed within the first")
	ring := flag.Bool("ring", false, "check going back in the recurrent states' ring (--state-ring) on check/'s prompt: the last boundary read again, the first one refused once dropped, a mark taken and put back")
	flag.Parse()
	dir := flag.Arg(0)
	ctx := context.Background()
	// the NPU's lock, as the chat engine takes it for an IRON export: with another process's model on
	// the NPU the two take turns, a change of hardware context a command (24 to 33 ms each), which
	// spoils both's times
	if err := llm.LockNPU(ctx); err != nil {
		log.Fatal(err)
	}
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	t0 := time.Now()
	m, err := iron.Open(ctx, dev, dir, log.Printf)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	m.StateBF16 = *stateBF16
	// Qwen4's n-gram rows: its table (in the export, or a checkpoint derived in the cache)
	if err := chat.OpenIronContextRows(m, dir); err != nil {
		log.Fatal(err)
	}
	if *flm {
		if ok, err := m.OpenFLM(ctx); err != nil || !ok {
			log.Fatalf("FastFlowLM's overlay: %v (the export holds its files: %v)", err, ok)
		}
	}
	log.Printf("loaded in %.1f s", time.Since(t0).Seconds())
	if *verify {
		verifyCheck(ctx, m)
		return
	}
	if *ring {
		ringCheck(ctx, m, dir)
		return
	}
	if *bench {
		benchCalls(ctx, m)
		return
	}
	if *depth {
		benchDepth(ctx, m)
		return
	}
	if *mtpDir != "" {
		mtpCheck(ctx, m, dir, *mtpDir, *text, *tokPath, *recordTokens)
		return
	}
	if *record != "" {
		recordCheck(ctx, m, *record, *text, *tokPath, *recordTokens, *recordCalls)
		return
	}
	if *prompt != "" {
		if path, ok := strings.CutPrefix(*prompt, "@"); ok {
			b, err := os.ReadFile(path)
			if err != nil {
				log.Fatal(err)
			}
			*prompt = string(b)
		}
		tmpl, err := chat.TemplateFor(*format)
		if err != nil {
			log.Fatal(err)
		}
		generate(ctx, m, tmpl, *prompt, *tokPath, *maxTokens, !*think)
		return
	}
	if *rewind != "" {
		rewindCheck(ctx, m, *rewind, *tokPath, int32(*bos), *split)
		return
	}
	if *forced != "" {
		teacher(ctx, m, *forced, *tokPath, int32(*bos), *split, *maxTokens, *logitsOut)
		return
	}
	if *nan {
		name := "model.layers.26.per_layer_embedding"
		img, _ := os.ReadFile(filepath.Join(dir, "bank_scratch_1.bin"))
		cmp := func(when string) {
			b, p, err := m.Buffer("decode", name)
			if err != nil {
				log.Fatal(err)
			}
			want := img[p.Offset : p.Offset+p.Bytes]
			first, last, n := -1, -1, 0
			for i := range b {
				if b[i] != want[i] {
					if first < 0 {
						first = i
					}
					last = i
					n++
				}
			}
			fmt.Printf("%s: %s differs from the image in %d bytes, [%d, %d] of %d\n", when, name, n, first, last, p.Bytes)
		}
		cmp("before the step")
		if _, err := m.Step(ctx, 7, 0); err != nil {
			log.Fatal(err)
		}
		cmp("after the step")
		type hit struct {
			name    string
			n, size int
			off     int
			arg     string
		}
		var hits []hit
		for name, p := range m.Buffers("decode") {
			if p.DType != "bfloat16" {
				continue
			}
			b, _, err := m.Buffer("decode", name)
			if err != nil {
				log.Fatal(err)
			}
			n := 0
			for i := 0; i+1 < len(b); i += 2 {
				h := binary.LittleEndian.Uint16(b[i:])
				if h&0x7f80 == 0x7f80 && h&0x7f != 0 {
					n++
				}
			}
			if n > 0 {
				hits = append(hits, hit{name, n, len(b) / 2, p.Offset, p.Argument})
			}
		}
		sort.Slice(hits, func(i, j int) bool { return seqNum(hits[i].name) < seqNum(hits[j].name) })
		for i, h := range hits {
			if i < 25 {
				fmt.Printf("%s: %d of %d NaN (%s +%d)\n", h.name, h.n, h.size, h.arg, h.off)
			}
		}
		fmt.Printf("%d buffers hold NaN\n", len(hits))
		return
	}
	var c check
	b, err := os.ReadFile(filepath.Join(dir, "check", "check.json"))
	if err != nil {
		log.Fatal(err)
	}
	if err := json.Unmarshal(b, &c); err != nil {
		log.Fatal(err)
	}
	ok := true
	history := append([]int32(nil), c.Prompt...)
	var logits []float32
	for k, call := range c.Calls {
		t := time.Now()
		if k == 0 && *stepsOnly {
			for i, tok := range history {
				if logits, err = m.Step(ctx, tok, i); err != nil {
					break
				}
				if i < 3 {
					top := argmax(logits)
					fmt.Printf("  step %d: top %d logit %v\n", i, top, logits[top])
				}
			}
		} else if k == 0 {
			logits, err = m.Prompt(ctx, history, 0)
		} else {
			logits, err = m.Step(ctx, history[len(history)-1], len(history)-1)
		}
		if err != nil {
			log.Fatalf("call %d: %v", k, err)
		}
		ms := time.Since(t).Seconds() * 1000
		want := readF32(filepath.Join(dir, "check", call.Logits))
		cos, rel := compare(logits, want)
		top := argmax(logits)
		fmt.Printf("call %d (%d tokens, %.1f ms): top %d (reference %d), cosine %.5f, worst difference %.3f of the largest logit\n", k, len(history), ms, top, call.Top, cos, rel)
		if !(cos >= 0.99) {
			ok = false
		}
		history = append(history, call.Top) // teacher-forced, as the reference
	}
	// Decode speed.
	t := time.Now()
	for i := 0; i < *steps; i++ {
		tok := argmax(logits)
		if logits, err = m.Step(ctx, tok, len(history)-1+i); err != nil {
			log.Fatal(err)
		}
	}
	el := time.Since(t).Seconds()
	fmt.Printf("decode: %d steps in %.2f s, %.1f tokens/s\n", *steps, el, float64(*steps)/el)
	if !ok {
		fmt.Println("FAIL")
		os.Exit(1)
	}
	fmt.Println("PASS")
}

func generate(ctx context.Context, m *iron.Model, tmpl chat.Template, text, tokPath string, maxTokens int, noThink bool) {
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		log.Fatal(err)
	}
	p, _, err := tmpl.Render([]chat.Message{{Role: "user", Content: chat.Content{Text: text}}}, nil, chat.Options{NoThink: noThink})
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(p)
	stops := map[int32]bool{}
	for _, s := range tmpl.Stops() {
		if id, ok := tok.ID(s); ok {
			stops[id] = true
		}
	}
	t := time.Now()
	logits, err := m.Prompt(ctx, ids, 0)
	if err != nil {
		log.Fatal(err)
	}
	ttft := time.Since(t)
	var out []int32
	dev := m.Device()
	p0, perr := dev.PowerSample()
	t = time.Now()
	for len(out) < maxTokens {
		next := argmax(logits)
		if stops[next] {
			break
		}
		out = append(out, next)
		fmt.Print(tok.Decode([]int32{next}, false))
		if logits, err = m.Step(ctx, next, len(ids)+len(out)-1); err != nil {
			log.Fatal(err)
		}
	}
	el := time.Since(t).Seconds()
	if p1, err := dev.PowerSample(); perr == nil && err == nil && len(out) > 0 {
		fmt.Printf("\n\ngeneration: %.2f W on average (%s), %.2f J per token", bonsaiai.AveragePower(p0, p1), p1.Scope, (p1.EnergyJ-p0.EnergyJ)/float64(len(out)))
	}
	fmt.Printf("\n\n%d prompt tokens in %.2f s (%.0f tokens/s); %d tokens in %.2f s (%.1f tokens/s)\n",
		len(ids), ttft.Seconds(), float64(len(ids))/ttft.Seconds(), len(out), el, float64(len(out))/el)
}

// benchCalls times the decode step and prompt calls of k tokens at the same position, after a
// prompt of 500 tokens: a call checking k-1 drafts costs what a prompt call of k costs.
func benchCalls(ctx context.Context, m *iron.Model) {
	toks := make([]int32, 600)
	for i := range toks {
		toks[i] = int32(1000 + i)
	}
	if _, err := m.Prompt(ctx, toks[:500], 0); err != nil {
		log.Fatal(err)
	}
	median := func(f func() error) float64 {
		var ts []float64
		for i := 0; i < 9; i++ {
			t := time.Now()
			if err := f(); err != nil {
				log.Fatal(err)
			}
			ts = append(ts, time.Since(t).Seconds()*1000)
		}
		sort.Float64s(ts)
		return ts[len(ts)/2]
	}
	step := median(func() error { _, err := m.Step(ctx, toks[500], 500); return err })
	fmt.Printf("decode step: %.1f ms\n", step)
	for _, k := range []int{2, 4, 8, m.Manifest.Config.PrefillChunk} {
		if k > m.Manifest.Config.PrefillChunk || k > 64 {
			continue
		}
		ms := median(func() error { _, err := m.Prompt(ctx, toks[500:500+k], 500); return err })
		fmt.Printf("prompt call of %d tokens: %.1f ms (%.2f decode steps)\n", k, ms, ms/step)
	}
}

// verifyCheck compares the version checking drafts with decode steps on the same tokens after a
// prompt of 500 tokens: each row's logits, then the step after keeping fewer rows (Keep), then
// the times of a check and of a decode step.
func verifyCheck(ctx context.Context, m *iron.Model) {
	R := m.VerifyRows()
	if R == 0 {
		log.Fatal("the export has no version checking drafts")
	}
	toks := make([]int32, 600)
	for i := range toks {
		toks[i] = int32(1000 + 7*i)
	}
	const at = 500
	if _, err := m.Prompt(ctx, toks[:at], 0); err != nil {
		log.Fatal(err)
	}
	saved, err := m.StateAt(at)
	if err != nil {
		log.Fatal(err)
	}
	steps := func(ts []int32) [][]float32 {
		if err := m.SetStateAt(at, saved); err != nil {
			log.Fatal(err)
		}
		var out [][]float32
		for i, t := range ts {
			l, err := m.Step(ctx, t, at+i)
			if err != nil {
				log.Fatal(err)
			}
			out = append(out, l)
		}
		return out
	}
	check := toks[at : at+R]
	want := steps(check)
	if err := m.SetStateAt(at, saved); err != nil {
		log.Fatal(err)
	}
	got, err := m.Verify(ctx, check, at)
	if err != nil {
		log.Fatal(err)
	}
	bad := 0
	for r := range got {
		cos, rel := compare(got[r], want[r])
		g, w := argmax(got[r]), argmax(want[r])
		fmt.Printf("row %d: cosine %.6f, largest error %.4f of the largest logit, top %d (decode %d)\n", r, cos, rel, g, w)
		if !(cos >= 0.99) { // NaN too
			bad++
		}
	}
	// keep k rows, then a decode step on another token: as k rows then that token by decode steps
	for k := 1; k < R; k++ {
		if err := m.SetStateAt(at, saved); err != nil {
			log.Fatal(err)
		}
		if _, err := m.Verify(ctx, check, at); err != nil {
			log.Fatal(err)
		}
		if err := m.Keep(at, k); err != nil {
			log.Fatal(err)
		}
		next := int32(4242 + k)
		l, err := m.Step(ctx, next, at+k)
		if err != nil {
			log.Fatal(err)
		}
		ref := steps(append(slices.Clone(check[:k]), next))
		cos, rel := compare(l, ref[k])
		fmt.Printf("keep %d, then a step: cosine %.6f, largest error %.4f, top %d (decode %d)\n", k, cos, rel, argmax(l), argmax(ref[k]))
		if !(cos >= 0.99) { // NaN too
			bad++
		}
	}
	// keep k rows, then a check from there (a check's states read where the last left them): its
	// first row as k rows then that token by decode steps
	for k := 1; k <= R; k++ {
		if err := m.SetStateAt(at, saved); err != nil {
			log.Fatal(err)
		}
		if _, err := m.Verify(ctx, check, at); err != nil {
			log.Fatal(err)
		}
		if err := m.Keep(at, k); err != nil {
			log.Fatal(err)
		}
		next := make([]int32, R)
		for i := range next {
			next[i] = int32(5151 + 3*k + i)
		}
		got, err := m.Verify(ctx, next, at+k)
		if err != nil {
			log.Fatal(err)
		}
		ref := steps(append(slices.Clone(check[:k]), next[0]))
		cos, rel := compare(got[0], ref[k])
		fmt.Printf("keep %d, then a check: cosine %.6f, largest error %.4f, top %d (decode %d)\n", k, cos, rel, argmax(got[0]), argmax(ref[k]))
		if !(cos >= 0.99) { // NaN too
			bad++
		}
	}
	median := func(f func() error) float64 {
		var ts []float64
		for i := 0; i < 15; i++ {
			if err := m.SetStateAt(at, saved); err != nil {
				log.Fatal(err)
			}
			t := time.Now()
			if err := f(); err != nil {
				log.Fatal(err)
			}
			ts = append(ts, time.Since(t).Seconds()*1000)
		}
		sort.Float64s(ts)
		return ts[len(ts)/2]
	}
	step := median(func() error { _, err := m.Step(ctx, check[0], at); return err })
	ver := median(func() error { _, err := m.Verify(ctx, check, at); return err })
	keep := median(func() error { return m.Keep(at, 1) })
	fmt.Printf("decode step %.1f ms; check of %d rows %.1f ms (%.2f steps); keep 1 row %.2f ms\n", step, R, ver, ver/step, keep)
	if bad > 0 {
		fmt.Println("FAIL")
		os.Exit(1)
	}
	fmt.Println("PASS")
}

// benchDepth reads a prompt of whole chunks up to the context, timing each chunk, and a decode
// step after each: the time grows with the position the attention reaches.
func benchDepth(ctx context.Context, m *iron.Model) {
	C, L := m.Manifest.Config.PrefillChunk, m.Manifest.Config.MaxSeqLen
	toks := make([]int32, L)
	for i := range toks {
		toks[i] = int32(1000 + (i*7919)%20000)
	}
	dev := m.Device()
	for start := 0; start < L-1; start += C {
		n := min(C, L-1-start) // the last chunk leaves a position for the decode step
		p0, perr := dev.PowerSample()
		t := time.Now()
		if _, err := m.Prompt(ctx, toks[start:start+n], start); err != nil {
			log.Fatalf("chunk at %d: %v", start, err)
		}
		chunk := time.Since(t).Seconds()
		if p1, err := dev.PowerSample(); perr == nil && err == nil {
			fmt.Printf("chunk of %d from %d: %.1f J, %.2f W on average (%s)\n", n, start, p1.EnergyJ-p0.EnergyJ, bonsaiai.AveragePower(p0, p1), p1.Scope)
		}
		t = time.Now()
		if _, err := m.Step(ctx, toks[start+n], start+n); err != nil {
			log.Fatalf("step at %d: %v", start+n, err)
		}
		fmt.Printf("chunk of %d from %d: %.2f s (%.0f tokens/s); decode step at %d: %.1f ms\n", n, start, chunk, float64(n)/chunk, start+n, time.Since(t).Seconds()*1000)
	}
}

// teacher reads the first split tokens of a text as a prompt, then feeds the next ones (up to
// max) one decode step at a time and writes the logits before each fed token (the prompt's
// last, then each step's) as float32 rows: two exports' rows compare position by position.
func teacher(ctx context.Context, m *iron.Model, path, tokPath string, bos int32, split, max int, out string) {
	text, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		log.Fatal(err)
	}
	ids := append([]int32{bos}, tok.Encode(string(text))...)
	if len(ids) < split+2 {
		log.Fatalf("%d tokens, fewer than -split %d and one to feed", len(ids), split)
	}
	ids = ids[:min(len(ids), split+max)]
	f, err := os.Create(out)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	// the negative log-likelihood of each next token, for the perplexity
	var nll float64
	nlls := 0
	score := func(l []float32, next int32) {
		top := l[argmax(l)]
		var sum float64
		for _, v := range l {
			sum += math.Exp(float64(v - top))
		}
		nll += math.Log(sum) - float64(l[next]-top)
		nlls++
	}
	write := func(l []float32) {
		if err := binary.Write(f, binary.LittleEndian, l); err != nil {
			log.Fatal(err)
		}
	}
	t0 := time.Now()
	logits, err := m.Prompt(ctx, ids[:split], 0)
	if err != nil {
		log.Fatal(err)
	}
	write(logits)
	score(logits, ids[split])
	var steps time.Duration // the decode steps alone (not the prompt, not the logits' writing)
	e0, eerr := m.Device().PowerSample()
	for p := split; p < len(ids)-1; p++ {
		t := time.Now()
		if logits, err = m.Step(ctx, ids[p], p); err != nil {
			log.Fatal(err)
		}
		steps += time.Since(t)
		write(logits)
		score(logits, ids[p+1])
	}
	fed := len(ids) - 1 - split
	if e1, err := m.Device().PowerSample(); eerr == nil && err == nil && fed > 0 {
		log.Printf("decode: %.2f W on average (%s), %.3f J a token", bonsaiai.AveragePower(e0, e1), e1.Scope, (e1.EnergyJ-e0.EnergyJ)/float64(fed))
	}
	if hits, misses, copying := m.PoolStats(); hits+misses > 0 {
		// experts in places (--expert-places): what the decode steps' choices cost
		log.Printf("experts' places: %d of the decode steps' %d choices copied in (%.1f %%), %.2f ms a step", misses, hits+misses,
			100*float64(misses)/float64(hits+misses), copying.Seconds()*1000/float64(fed))
	}
	log.Printf("perplexity %.4f over %d next tokens (mean NLL %.5f)", math.Exp(nll/float64(nlls)), nlls, nll/float64(nlls))
	log.Printf("%d tokens: %d prompt, %d fed, %d rows of %d logits in %.1f s (a decode step %.2f ms)", len(ids), split, fed, len(ids)-split, len(logits), time.Since(t0).Seconds(), steps.Seconds()*1000/float64(fed))
	ids32 := make([]byte, 4*len(ids))
	for i, id := range ids {
		binary.LittleEndian.PutUint32(ids32[4*i:], uint32(id))
	}
	if err := os.WriteFile(out+".ids", ids32, 0o644); err != nil {
		log.Fatal(err)
	}
}

// recordCheck writes a check from this export's own logits: the first n tokens of the text
// (repeated past its end), then calls-1 greedy decode steps. Run on another export of the same
// model (its check/), ironlm compares the two exports call by call.
func recordCheck(ctx context.Context, m *iron.Model, dir, textPath, tokPath string, n, calls int) {
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		log.Fatal(err)
	}
	b, err := os.ReadFile(textPath)
	if err != nil {
		log.Fatal(err)
	}
	var ids []int32
	for len(ids) < n {
		ids = append(ids, tok.Encode(string(b))...)
	}
	ids = ids[:n]
	if err := os.MkdirAll(dir, 0o755); err != nil {
		log.Fatal(err)
	}
	c := check{Prompt: ids}
	history := append([]int32(nil), ids...)
	var logits []float32
	for k := 0; k < calls; k++ {
		t := time.Now()
		if k == 0 {
			logits, err = m.Prompt(ctx, history, 0)
		} else {
			logits, err = m.Step(ctx, history[len(history)-1], len(history)-1)
		}
		if err != nil {
			log.Fatalf("call %d: %v", k, err)
		}
		name := fmt.Sprintf("logits_%d.bin", k)
		out := make([]byte, 4*len(logits))
		for i, v := range logits {
			binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(v))
		}
		if err := os.WriteFile(filepath.Join(dir, name), out, 0o644); err != nil {
			log.Fatal(err)
		}
		top := argmax(logits)
		c.Calls = append(c.Calls, struct {
			Tokens int    `json:"tokens"`
			Logits string `json:"logits"`
			Top    int32  `json:"top"`
		}{len(history), name, top})
		fmt.Printf("call %d (%d tokens, %.1f ms): top %d\n", k, len(history), time.Since(t).Seconds()*1000, top)
		history = append(history, top)
	}
	j, err := json.Marshal(c)
	if err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "check.json"), append(j, '\n'), 0o644); err != nil {
		log.Fatal(err)
	}
}

// mtpCheck runs a prompt of n tokens of textPath, picks its next token, and runs the MTP layer on
// it from its own position 0 (its cache empty: row 0 attends to itself alone), writing row 0's
// logits and the ids into dir.
func mtpCheck(ctx context.Context, m *iron.Model, export, dir, textPath, tokPath string, n int) {
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		log.Fatal(err)
	}
	b, err := os.ReadFile(textPath)
	if err != nil {
		log.Fatal(err)
	}
	var ids []int32
	for len(ids) < n {
		ids = append(ids, tok.Encode(string(b))...)
	}
	ids = ids[:n]
	logits, err := m.Prompt(ctx, ids, 0)
	if err != nil {
		log.Fatal(err)
	}
	next := argmax(logits)
	R := m.MTPRows()
	in := make([]int32, R)
	for i := range in {
		in[i] = next
	}
	t := time.Now()
	rows, err := m.MTP(ctx, in, 0)
	if err != nil {
		log.Fatal(err)
	}
	// a head on the draft vocabulary (draft-vocab.json): its logits back at their tokens, the rest
	// far below
	if b, err := os.ReadFile(filepath.Join(export, "draft-vocab.json")); err == nil {
		var ids []int32
		if err := json.Unmarshal(b, &ids); err != nil {
			log.Fatal(err)
		}
		for r, row := range rows {
			full := make([]float32, m.Manifest.Config.VocabSize)
			for i := range full {
				full[i] = -1e30
			}
			for i, id := range ids {
				full[id] = row[i]
			}
			rows[r] = full
		}
	}
	fmt.Printf("mtp: %.1f ms, next %d, draft %d\n", time.Since(t).Seconds()*1000, next, argmax(rows[0]))
	t = time.Now()
	if _, err := m.MTP(ctx, in, 0); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("mtp again: %.1f ms\n", time.Since(t).Seconds()*1000)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		log.Fatal(err)
	}
	out := make([]byte, 4*len(rows[0]))
	for i, v := range rows[0] {
		binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(v))
	}
	if err := os.WriteFile(filepath.Join(dir, "mtp_0.bin"), out, 0o644); err != nil {
		log.Fatal(err)
	}
	j, _ := json.Marshal(map[string]any{"prompt": ids, "next": next, "logits": "mtp_0.bin"})
	if err := os.WriteFile(filepath.Join(dir, "mtp.json"), append(j, '\n'), 0o644); err != nil {
		log.Fatal(err)
	}
}

// ringCheck goes back in the recurrent states' ring: check/'s prompt read, then read again from its
// last chunk boundary (the same logits), its first boundary refused once the ring has dropped it,
// and a mark at its end (StateAt) put back after decode steps (the same step's logits).
func ringCheck(ctx context.Context, m *iron.Model, dir string) {
	b, err := os.ReadFile(filepath.Join(dir, "check", "check.json"))
	if err != nil {
		log.Fatal(err)
	}
	var c check
	if err := json.Unmarshal(b, &c); err != nil {
		log.Fatal(err)
	}
	P, C := c.Prompt, m.Manifest.Config.PrefillChunk
	if len(P) <= 4*C {
		log.Fatalf("-ring: a prompt of %d tokens: more than 4 chunks of %d, to go round a ring", len(P), C)
	}
	full, err := m.Prompt(ctx, P, 0)
	if err != nil {
		log.Fatal(err)
	}
	ok := true
	last := (len(P) - 1) / C * C
	if _, err := m.StateAt(last); err != nil {
		fmt.Printf("the state at the last boundary %d: %v\n", last, err)
		ok = false
	}
	if _, err := m.StateAt(C); err == nil {
		fmt.Printf("the state at the first boundary %d still read (no ring, or one of more chunks than the prompt's)\n", C)
	} else {
		fmt.Printf("the first boundary %d: %v (as it should)\n", C, err)
	}
	if _, err := m.Prompt(ctx, P[C:], C); err == nil {
		fmt.Println("a prompt from the dropped boundary was read")
		ok = false
	}
	again, err := m.Prompt(ctx, P[last:], last)
	if err != nil {
		log.Fatalf("read again from %d: %v", last, err)
	}
	cos, rel := compare(again, full)
	fmt.Printf("read again from %d: cosine %.6f, worst difference %.4f\n", last, cos, rel)
	if cos < 0.9999 {
		ok = false
	}
	// a mark at the end, decode steps past it, then back to it
	n := len(P)
	mark, err := m.StateAt(n)
	if err != nil {
		log.Fatal(err)
	}
	tok := argmax(again)
	first, err := m.Step(ctx, tok, n)
	if err != nil {
		log.Fatal(err)
	}
	for i := 1; i < 2*C; i++ { // past the next boundary: the ring's slots move on
		if _, err := m.Step(ctx, argmax(first), n+i); err != nil {
			log.Fatal(err)
		}
	}
	if err := m.SetStateAt(n, mark); err != nil {
		log.Fatal(err)
	}
	back, err := m.Step(ctx, tok, n)
	if err != nil {
		log.Fatal(err)
	}
	cos, rel = compare(back, first)
	fmt.Printf("back to the mark at %d after %d steps: cosine %.6f, worst difference %.4f\n", n, 2*C, cos, rel)
	if want := 0.9999; cos < want && !m.StateBF16 || cos < 0.99 { // a mark in bf16 is not exact
		ok = false
	}
	if !ok {
		fmt.Println("FAIL")
		os.Exit(1)
	}
	fmt.Println("PASS")
}

// rewindCheck checks a sequence's state where it goes back: a prompt of n tokens of path, 200
// decode steps after it (more than a sliding window's ring), then (1) a step again at n+50 (the
// rings filled again from the rows), (2) the rows of [0, n+200) exported, another prompt over
// them, the rows imported and the step at n+200, (3) a prompt resumed at n-300 (no chunk
// boundary) and the step at n: (1) and (2) the same logits as the first time, (3) close.
func rewindCheck(ctx context.Context, m *iron.Model, path, tokPath string, bos int32, n int) {
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	ids := append([]int32{bos}, tok.Encode(string(text))...)
	if len(ids) < n+201 {
		log.Fatalf("%s: %d tokens, %d wanted", path, len(ids), n+201)
	}
	step := func(p int) []float32 {
		l, err := m.Step(ctx, ids[p], p)
		if err != nil {
			log.Fatalf("step at %d: %v", p, err)
		}
		return slices.Clone(l)
	}
	diff := func(what string, a, b []float32, exact bool) bool {
		var worst float64
		for i := range a {
			worst = max(worst, math.Abs(float64(a[i]-b[i])))
		}
		ok := worst == 0 || !exact && worst < 1 && argmax(a) == argmax(b)
		log.Printf("%s: logits at most %.4g apart, top %d / %d: %v", what, worst, argmax(a), argmax(b), map[bool]string{true: "ok", false: "DIFFERENT"}[ok])
		return ok
	}
	first, err := m.Prompt(ctx, ids[:n], 0)
	if err != nil {
		log.Fatal(err)
	}
	first = slices.Clone(first)
	at := map[int][]float32{}
	for p := n; p <= n+200; p++ {
		at[p] = step(p)
	}
	ok := diff("(1) a step again at n+50", step(n+50), at[n+50], true)
	for p := n + 51; p < n+200; p++ { // back where the rows were
		step(p)
	}
	rows, err := m.ExportRows(0, n+200)
	if err != nil {
		log.Fatal(err)
	}
	if _, err := m.Prompt(ctx, ids[n+200-1000:n+200], 0); err != nil { // other rows in their place
		log.Fatal(err)
	}
	if err := m.ImportRows(0, rows); err != nil {
		log.Fatal(err)
	}
	ok = diff("(2) the rows put back, the step at n+200", step(n+200), at[n+200], true) && ok
	if _, err := m.Prompt(ctx, ids[n-300:n], n-300); err != nil {
		log.Fatal(err)
	}
	ok = diff("(3) a prompt resumed at n-300, the step at n", step(n), at[n], false) && ok
	if !ok {
		fmt.Println("FAIL")
		os.Exit(1)
	}
	fmt.Println("PASS")
}
