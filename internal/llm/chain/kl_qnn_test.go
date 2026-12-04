//go:build windows && arm64

package chain_test

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"math"
	"net"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	_ "github.com/shibukawa/bonsaiai/internal/llm/archs"
	"github.com/shibukawa/bonsaiai/internal/llm/calib"
	"github.com/shibukawa/bonsaiai/internal/llm/chain"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/qnn"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// TestQNNKL compares two conversions of one chat model on the Hexagon NPU as they run (the chain:
// parts on the HTP, a mixture of experts' experts on the CPU), a token at a time over texts: the
// KL divergence of the second's next-token distribution from the first's, and how often their
// most likely tokens agree. BONSAIAI_TEST_QNN_KL=REF,OTHER,... (the manifests, *.parts.json),
// or with BONSAIAI_TEST_QNN_KL_REF=cpu every one against the model on the CPU's float32 with the
// same experts (calib.RoutedCPU: a mixture of experts' conversion of experts on the host),
// BONSAIAI_TEST_QNN_KL_DIR the checkpoint (config.json, tokenizer.json, the weights for the
// embeddings), BONSAIAI_TEST_QNN_KL_TEXTS (files; testdata/texts' README and Go by default),
// BONSAIAI_TEST_QNN_KL_N tokens of each (128), BONSAIAI_TEST_QNN_KL_CACHE the compile cache.
func TestQNNKL(t *testing.T) {
	pair, dir := os.Getenv("BONSAIAI_TEST_QNN_KL"), os.Getenv("BONSAIAI_TEST_QNN_KL_DIR")
	if pair == "" || dir == "" {
		t.Skip("BONSAIAI_TEST_QNN_KL or BONSAIAI_TEST_QNN_KL_DIR not set")
	}
	paths := strings.Split(pair, ",")
	cpu := os.Getenv("BONSAIAI_TEST_QNN_KL_REF") == "cpu"
	if len(paths) < 2 && !cpu {
		t.Fatalf("BONSAIAI_TEST_QNN_KL=%q: REF,OTHER", pair)
	}
	n, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_KL_N"), "128"))
	a, mdl, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	weights := filepath.Join(dir, "model.safetensors")
	if _, err := os.Stat(weights + ".index.json"); err == nil {
		weights += ".index.json"
	}
	w, err := llm.OpenWeights(weights, a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	repo := filepath.Join("..", "..", "..", "testdata", "texts")
	texts := cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_KL_TEXTS"), filepath.Join(repo, "readme.md")+","+filepath.Join(repo, "engine.go"))
	var seqs [][]int32
	for _, p := range strings.Split(texts, ",") {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		ids := tok.Encode(string(raw))
		seqs = append(seqs, ids[:min(n, len(ids))])
	}
	ctx := context.Background()
	opts := []bonsaiai.Option{bonsaiai.WithBackend("qnn")}
	if c := os.Getenv("BONSAIAI_TEST_QNN_KL_CACHE"); c != "" {
		opts = append(opts, bonsaiai.WithCacheDir(c))
	}
	dev, err := bonsaiai.Open(ctx, opts...)
	if err != nil {
		t.Skipf("no Hexagon NPU: %v", err)
	}
	defer dev.Close()
	cached := mdl.(llm.Cached)
	// logits of every token of every text, by conversion
	logits := func(p decode.Program) [][][]float32 {
		var out [][][]float32
		for _, ids := range seqs {
			s, err := decode.New(p, cached)
			if err != nil {
				t.Fatal(err)
			}
			var ls [][]float32
			for _, id := range ids {
				r, err := llm.TokenRow(w, mdl, id)
				if err != nil {
					t.Fatal(err)
				}
				l, err := s.Step([][]float32{r})
				if err != nil {
					t.Fatal(err)
				}
				ls = append(ls, append([]float32(nil), l...))
			}
			out = append(out, ls)
		}
		return out
	}
	run := func(path string) [][][]float32 {
		c, err := chain.Open(ctx, dev, path)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		return logits(c.Program(ctx))
	}
	var ref [][][]float32
	refName := "the CPU's float32"
	if cpu {
		man, err := llm.ReadManifest(paths[0])
		if err != nil {
			t.Fatal(err)
		}
		if man.Experts == nil || man.Experts.Host == nil {
			t.Fatalf("%s's experts are not the host's", paths[0])
		}
		longest := 0
		for _, ids := range seqs {
			longest = max(longest, len(ids))
		}
		p, done, err := calib.RoutedCPU(mdl, w, llm.Options{Format: "fp16", Params: map[string]string{}}, man.Experts.Host, (longest+63)/64*64+64)
		if err != nil {
			t.Fatal(err)
		}
		ref = logits(p)
		done()
	} else {
		ref, refName, paths = run(paths[0]), filepath.Base(paths[0]), paths[1:]
	}
	logSoftmax := func(l []float32) []float64 {
		m := math.Inf(-1)
		for _, v := range l {
			m = math.Max(m, float64(v))
		}
		var s float64
		for _, v := range l {
			s += math.Exp(float64(v) - m)
		}
		out := make([]float64, len(l))
		for i, v := range l {
			out[i] = float64(v) - m - math.Log(s)
		}
		return out
	}
	argmax := func(l []float32) int {
		best := 0
		for i, v := range l {
			if v > l[best] {
				best = i
			}
		}
		return best
	}
	for _, path := range paths {
		other := run(path)
		for i := range seqs {
			var kl float64
			agree := 0
			for j := range ref[i] {
				p, q := logSoftmax(ref[i][j]), logSoftmax(other[i][j])
				for k := range p {
					if p[k] > -30 {
						kl += math.Exp(p[k]) * (p[k] - q[k])
					}
				}
				if argmax(ref[i][j]) == argmax(other[i][j]) {
					agree++
				}
			}
			t.Logf("text %d, %d tokens: KL %.4f, top-1 agreement %.1f %% (%s against %s)", i, len(ref[i]), kl/float64(len(ref[i])), 100*float64(agree)/float64(len(ref[i])), filepath.Base(path), refName)
		}
	}
}

// TestQNNGreedy continues a text (BONSAIAI_TEST_QNN_GEN_TEXT) greedily on a conversion of the
// Hexagon NPU as it runs (BONSAIAI_TEST_QNN_GEN, a manifest; BONSAIAI_TEST_QNN_KL_DIR the
// checkpoint), BONSAIAI_TEST_QNN_GEN_N tokens (16), and shows the text and each token's top logit.
func TestQNNGreedy(t *testing.T) {
	path, dir := os.Getenv("BONSAIAI_TEST_QNN_GEN"), os.Getenv("BONSAIAI_TEST_QNN_KL_DIR")
	if path == "" || dir == "" {
		t.Skip("BONSAIAI_TEST_QNN_GEN or BONSAIAI_TEST_QNN_KL_DIR not set")
	}
	n, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_GEN_N"), "16"))
	text := cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_GEN_TEXT"), "The capital of Japan is")
	a, mdl, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	weights := filepath.Join(dir, "model.safetensors")
	if _, err := os.Stat(weights + ".index.json"); err == nil {
		weights += ".index.json"
	}
	w, err := llm.OpenWeights(weights, a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	opts := []bonsaiai.Option{bonsaiai.WithBackend("qnn")}
	if c := os.Getenv("BONSAIAI_TEST_QNN_KL_CACHE"); c != "" {
		opts = append(opts, bonsaiai.WithCacheDir(c))
	}
	dev, err := bonsaiai.Open(ctx, opts...)
	if err != nil {
		t.Skipf("no Hexagon NPU: %v", err)
	}
	defer dev.Close()
	c, err := chain.Open(ctx, dev, path)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	p := c.Program(ctx)
	if p.RunPart != nil && os.Getenv("BONSAIAI_TEST_QNN_GEN_SCAN") != "" {
		// the first part whose outputs hold Inf or NaN, with their largest magnitude
		run, seen := p.RunPart, false
		p.RunPart = func(i int) error {
			if !seen {
				for name, b := range p.In {
					v := make([]float32, len(b)/2)
					vecops.F16ToF32(v, b)
					bad := 0
					for _, x := range v {
						if math.IsInf(float64(x), 0) || x != x {
							bad++
						}
					}
					if bad > 0 {
						t.Logf("before part %d: input %s has %d of %d Inf or NaN", i, name, bad, len(v))
					}
				}
			}
			err := run(i)
			if os.Getenv("BONSAIAI_TEST_QNN_GEN_SCAN") == "rows" && i <= 4 {
				// row 0's largest magnitude of each output of the stage
				names := slices.Sorted(maps.Keys(p.Out))
				for _, n := range slices.Sorted(maps.Keys(p.In)) {
					names = append(names, "in:"+n)
				}
				var line []string
				for _, name := range names {
					sh, b := p.OutShape[name], p.Out[name]
					if n, ok := strings.CutPrefix(name, "in:"); ok {
						sh, b = p.InShape[n], p.In[n]
					}
					if len(sh) < 2 {
						continue
					}
					v := make([]float32, len(b)/2)
					vecops.F16ToF32(v, b)
					last, n := sh[len(sh)-1], sh[len(sh)-2]
					m := float32(0)
					for k, x := range v {
						if (k/last)%n == 0 {
							m = max(m, float32(math.Abs(float64(x))))
						}
					}
					line = append(line, fmt.Sprintf("%s %.4g", name, m))
				}
				t.Logf("stage %d: %s", i, strings.Join(line, ", "))
			}
			if seen {
				return err
			}
			for name, b := range p.Out {
				v := make([]float32, len(b)/2)
				vecops.F16ToF32(v, b)
				bad, m := 0, float32(0)
				for _, x := range v {
					if math.IsInf(float64(x), 0) || x != x {
						bad++
					} else {
						m = max(m, float32(math.Abs(float64(x))))
					}
				}
				if bad > 0 {
					// the rows (positions) of the Inf or NaN, by the output's shape (.., rows, last)
					sh := p.OutShape[name]
					rows := map[int]bool{}
					if len(sh) >= 2 {
						last, n := sh[len(sh)-1], sh[len(sh)-2]
						for k, x := range v {
							if math.IsInf(float64(x), 0) || x != x {
								rows[(k/last)%n] = true
							}
						}
					}
					rs := slices.Sorted(maps.Keys(rows))
					t.Logf("part %d: %s %v has %d of %d Inf or NaN (largest finite %g), rows %v", i, name, sh, bad, len(v), m, rs[:min(len(rs), 12)])
					seen = true
				}
			}
			return err
		}
	}
	s, err := decode.New(p, mdl.(llm.Cached))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("waves (several steps a stage at a time): %v", s.Waves())
	ids := tok.Encode(text)
	var l []float32
	var rows [][]float32
	batch := os.Getenv("BONSAIAI_TEST_QNN_GEN_BATCH") != "" // the text in one call, as a prompt is read
	for _, id := range ids {
		r, err := llm.TokenRow(w, mdl, id)
		if err != nil {
			t.Fatal(err)
		}
		if batch {
			rows = append(rows, r)
			continue
		}
		if l, err = s.Step([][]float32{r}); err != nil {
			t.Fatal(err)
		}
	}
	for len(rows) > 0 { // in calls of up to the program's tokens
		n := min(len(rows), p.InShape["x"][1])
		if l, err = s.Step(rows[:n]); err != nil {
			t.Fatal(err)
		}
		rows = rows[n:]
	}
	var out []int32
	for range n {
		best := 0
		for i, v := range l {
			if v > l[best] {
				best = i
			}
		}
		out = append(out, int32(best))
		t.Logf("token %d (%q), logit %.2f", best, tok.Decode([]int32{int32(best)}, false), l[best])
		r, err := llm.TokenRow(w, mdl, int32(best))
		if err != nil {
			t.Fatal(err)
		}
		if l, err = s.Step([][]float32{r}); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("%s|%s", text, tok.Decode(out, false))
}

// TestQNNLoadMany loads every program of the manifests (BONSAIAI_TEST_QNN_LOAD, comma separated:
// their parts, attention and mass programs) on the Hexagon NPU one after another and shows the
// process's private memory after each, to find what the NPU's process runs out of. _SKIP leaves
// out the programs whose file names have one of its comma separated strings (q128-last.part37:
// the prompt's head), _SMALLER=1 loads the attention programs over shorter chunks too, _RUN=1 runs each once, and _SHARED=1 then registers the attention program's k (shared memory, as a
// session's cache chunks) until the HTP takes no more: the room the loaded programs leave.
func TestQNNLoadMany(t *testing.T) {
	spec := os.Getenv("BONSAIAI_TEST_QNN_LOAD")
	if spec == "" {
		t.Skip("BONSAIAI_TEST_QNN_LOAD not set")
	}
	ctx := context.Background()
	opts := []bonsaiai.Option{bonsaiai.WithBackend("qnn")}
	if c := os.Getenv("BONSAIAI_TEST_QNN_KL_CACHE"); c != "" {
		opts = append(opts, bonsaiai.WithCacheDir(c))
	}
	dev, err := bonsaiai.Open(ctx, opts...)
	if err != nil {
		t.Skipf("no Hexagon NPU: %v", err)
	}
	defer dev.Close()
	gr, err := dev.Graph()
	if err != nil {
		t.Fatal(err)
	}
	rounds, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_LOAD_ROUNDS"), "1"))
	for round := 1; round <= rounds; round++ {
		// every program loaded, then closed before the next round: whether closing gives the
		// HTP's mappings back
		var total int64
		var graphs []*bonsaiai.Graph
		failed := false
		for _, mp := range strings.Split(spec, ",") {
			man, err := llm.ReadManifest(mp)
			if err != nil {
				t.Fatal(err)
			}
			recs := slices.Clone(man.Parts)
			if man.Attention != nil {
				recs = append(recs, *man.Attention)
			}
			if man.Mass != nil {
				recs = append(recs, *man.Mass)
			}
			if os.Getenv("BONSAIAI_TEST_QNN_LOAD_SMALLER") != "" && man.Attention != nil {
				// the attention programs over shorter chunks too, as the chain loads them
				sm := man.Smaller
				if llm.HasSinks(man) {
					if sm, err = llm.ReadSinkSmaller(man.Attention.Path); err != nil {
						t.Fatal(err)
					}
				}
				recs = append(recs, sm...)
			}
			for _, r := range recs {
				skip := false
				for _, x := range strings.Split(os.Getenv("BONSAIAI_TEST_QNN_LOAD_SKIP"), ",") {
					skip = skip || (x != "" && strings.Contains(filepath.Base(r.Path), x))
				}
				if skip {
					continue
				}
				g, err := gr.Compile(ctx, bonsaiai.GraphSource{Path: r.Path})
				total += r.WeightBytes
				if err != nil {
					t.Logf("round %d: %s: %v (weights so far %.2f GiB, private %.2f GiB)", round, filepath.Base(r.Path), err, float64(total)/(1<<30), privateGiB())
					failed = true
					break
				}
				graphs = append(graphs, g)
			}
			if failed {
				break
			}
		}
		t.Logf("round %d: %d programs, %.2f GiB of weights, private %.2f GiB, all loaded: %v", round, len(graphs), float64(total)/(1<<30), privateGiB(), !failed)
		if os.Getenv("BONSAIAI_TEST_QNN_LOAD_RUN") != "" {
			// every program run once (zeros in): what a run maps besides the load
			var keep []*bonsaiai.Buffer
			ran := 0
			for _, g := range graphs {
				req, err := g.NewRequest()
				if err != nil {
					t.Fatal(err)
				}
				for _, a := range g.Args() {
					var b *bonsaiai.Buffer
					if a.Kind == bonsaiai.ArgOutput {
						b, err = g.AllocOutput(a.Index)
					} else {
						b, err = g.AllocInput(a.Index)
					}
					if err != nil {
						t.Fatal(err)
					}
					keep = append(keep, b)
					req.Bind(a.Index, b)
				}
				if err := req.Run(ctx); err != nil {
					t.Logf("round %d: run %d: %v", round, ran, err)
					break
				}
				ran++
				req.Close()
			}
			t.Logf("round %d: %d programs ran", round, ran)
			defer func() {
				for _, b := range keep {
					b.Close()
				}
			}()
		}
		if os.Getenv("BONSAIAI_TEST_QNN_LOAD_SHARED") != "" && len(graphs) > 0 {
			// the last attention program's k registered again and again until the HTP refuses
			var bufs []*bonsaiai.Buffer
			var got int64
			for _, g := range slices.Backward(graphs) {
				k := -1
				for _, a := range g.Args() {
					if a.Name == "k" {
						k = a.Index
					}
				}
				if k < 0 {
					continue
				}
				for len(bufs) < 4000 {
					before, _ := qnn.SharedLive()
					b, err := g.AllocInput(k)
					if after, _ := qnn.SharedLive(); err != nil || b == nil || after == before { // not registered: a copied buffer
						if b != nil {
							b.Close()
						}
						break
					}
					bufs, got = append(bufs, b), got+int64(b.Size())
				}
				break
			}
			t.Logf("round %d: %d buffers of shared memory registered, %.0f MiB", round, len(bufs), float64(got)/(1<<20))
			conn := echoConn(t)
			for _, b := range bufs {
				b.Close()
			}
			if _, err := conn.Write([]byte("ping")); err != nil {
				t.Errorf("round %d: a connection after the buffers closed: %v", round, err)
			} else if _, err := conn.Read(make([]byte, 4)); err != nil {
				t.Errorf("round %d: a connection after the buffers closed: %v", round, err)
			}
			conn.Close()
		}
		for _, g := range graphs {
			g.Close()
		}
		t.Logf("round %d: closed, private %.2f GiB", round, privateGiB())
		debug.FreeOSMemory() // the heap given back: what stays is not Go's
		t.Logf("round %d: closed, Go's heap given back, private %.2f GiB", round, privateGiB())
	}
}

// echoConn is a connection over a Unix socket to an echo server of the test's.
func echoConn(t *testing.T) net.Conn {
	sock := filepath.Join(t.TempDir(), "echo.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func() {
				buf := make([]byte, 64)
				for {
					n, err := c.Read(buf)
					if err != nil {
						c.Close()
						return
					}
					c.Write(buf[:n])
				}
			}()
		}
	}()
	c, err := net.Dial("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// privateGiB is the process's private bytes (PROCESS_MEMORY_COUNTERS_EX.PrivateUsage), in GiB.
func privateGiB() float64 {
	var c struct {
		cb                                                   uint32
		pageFaults                                           uint32
		peakWS, ws, peakPaged, paged, peakNonPaged, nonPaged uintptr
		pagefile, peakPagefile, private                      uintptr
	}
	c.cb = uint32(unsafe.Sizeof(c))
	p, _ := syscall.GetCurrentProcess()
	syscall.NewLazyDLL("psapi.dll").NewProc("GetProcessMemoryInfo").Call(uintptr(p), uintptr(unsafe.Pointer(&c)), uintptr(c.cb))
	return float64(c.private) / (1 << 30)
}
