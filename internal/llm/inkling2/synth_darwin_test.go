package inkling2

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// TestSyntheticSpeedOnNeuralEngine times Inkling-2-Mini's shapes on this machine without its
// weights: BONSAIAI_TEST_INKLING2_SYNTH is a directory where a derived checkpoint of random
// values is written once (writeSynthetic: the experts' 15.8 GB in their forms, NVFP4 and Q8, and
// the rest in bf16, about 20 GB, a minute or two) and the programs are converted (lut8, the
// output layer lut6r, a cache of 8192, as the recipe's). Then a prompt of 33 tokens a token a
// step (or with BONSAIAI_TEST_INKLING2_PROMPT=1 in one call of the program of 128) and
// BONSAIAI_TEST_INKLING2_GEN tokens (default 128), each a random one: the times only. The
// random router chooses its experts more evenly than the model's (none hotter than the others),
// so where they do not all stay in memory more of them are read than with the real weights.
func TestSyntheticSpeedOnNeuralEngine(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_INKLING2_SYNTH")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_INKLING2_SYNTH: where to write the synthetic checkpoint and programs")
	}
	ctx := context.Background()
	if infos, err := (coreai.Provider{}).Enumerate(ctx); err != nil || len(infos) == 0 {
		t.Skip("no Core AI")
	}
	dir, _ = filepath.Abs(dir)
	ckpt := filepath.Join(dir, "checkpoint")
	if _, err := os.Stat(filepath.Join(ckpt, "config.json")); err != nil {
		start := time.Now()
		writeSynthetic(t, ckpt)
		t.Logf("the synthetic checkpoint written in %.0f s", time.Since(start).Seconds())
	}
	c, err := LoadConfig(filepath.Join(ckpt, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(ckpt, "model.safetensors.index.json"), Arch)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	prompt := os.Getenv("BONSAIAI_TEST_INKLING2_PROMPT") == "1"
	opts := llm.Options{Seq: 1, Cache: 8192, Format: "lut8", Quant: "kmeans-minmax", FormatFor: []string{"unembed=lut6r"}, Params: map[string]string{}}
	export := filepath.Join(dir, "export-q1")
	if prompt {
		export = filepath.Join(dir, "export-prompt")
	}
	if err := os.MkdirAll(export, 0o755); err != nil {
		t.Fatal(err)
	}
	base := filepath.Join(export, "inkling2-lut8")
	progs := []llm.AIProgram{{Out: base + "-q1", Name: "q1", Options: opts}}
	paths := []string{base + "-q1.parts.json"}
	if prompt {
		pre := opts
		pre.Seq, pre.LastRow = 128, true
		progs = append(progs, llm.AIProgram{Out: base + "-q128-last", Name: "q128-last", Options: pre})
		paths = append(paths, base+"-q128-last.parts.json")
	}
	if _, err := os.Stat(paths[len(paths)-1]); err != nil {
		start := time.Now()
		if paths, err = llm.ConvertAI(Arch, c, w, base, "any", progs, os.Stderr); err != nil {
			t.Fatal(err)
		}
		t.Logf("converted in %.0f s", time.Since(start).Seconds())
	}
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithBackend("coreai"), bonsaiai.WithPlacement(bonsaiai.PlacementPrefer), bonsaiai.WithCacheDir(filepath.Join(export, "cache")))
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	start := time.Now()
	sess, closer, err := runner.OpenSession(ctx, dev, paths, c)
	if err != nil {
		t.Fatal(err)
	}
	defer closer.Close()
	t.Logf("loaded in %.1f s", time.Since(start).Seconds())
	r := rand.New(rand.NewPCG(1, 2))
	token := func() []float32 {
		x, err := llm.Embed(w, c, []int32{int32(r.IntN(c.UnpaddedVocab))})
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	vocab := c.UnpaddedVocab
	finite := func(y []float32) {
		for _, v := range y[len(y)-vocab:] {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("logits not finite (%v): the synthetic values overflow, the times mean nothing", v)
			}
		}
	}
	const promptLen = 33
	t0 := time.Now()
	if prompt {
		var xs [][]float32
		for range promptLen {
			xs = append(xs, token())
		}
		y, err := sess.Step(xs)
		if err != nil {
			t.Fatal(err)
		}
		finite(y)
	} else {
		for range promptLen {
			y, err := sess.Step([][]float32{token()})
			if err != nil {
				t.Fatal(err)
			}
			finite(y)
		}
	}
	how := "a token a step"
	if prompt {
		how = "in one call"
	}
	t.Logf("a prompt of %d tokens %s: %.2f s", promptLen, how, time.Since(t0).Seconds())
	gen := 128
	if v, err := strconv.Atoi(os.Getenv("BONSAIAI_TEST_INKLING2_GEN")); err == nil && v > 0 {
		gen = v
	}
	t0 = time.Now()
	for range gen {
		y, err := sess.Step([][]float32{token()})
		if err != nil {
			t.Fatal(err)
		}
		finite(y)
	}
	d := time.Since(t0)
	t.Logf("%d tokens generated in %.1f s (%.1f tokens/s)", gen, d.Seconds(), float64(gen)/d.Seconds())
}

// writeSynthetic writes a derived checkpoint of Inkling-2-Mini's shapes (testdata's config) with
// random values into dir, as DeriveHostExperts lays one out: each layer's experts in a file of
// their own, NVFP4 (random e2m1 bytes, FP8 scales of 2^-2 to 2^-1, each expert's factor 0.01:
// weights up to about 0.03) for layers 0 to 19 and Q8 (random int8, an fp16 scale of 2^-12 a 32)
// for 20 to 23, and the other tensors in bf16, llm.Synthetic's (uniform in ±0.1).
func writeSynthetic(t *testing.T, dir string) {
	t.Helper()
	c, err := LoadConfig("testdata/inkling-2-mini.config.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	weightMap := map[string]string{}
	var total int64
	write := func(file string, outs []safetensors.Out) {
		for _, o := range outs {
			weightMap[o.Name] = file
			total += o.Size
		}
		if err := safetensors.Write(filepath.Join(dir, file), outs, map[string]string{"format": "pt"}); err != nil {
			t.Fatal(err)
		}
	}
	// the tensors besides the experts, in bf16
	syn := llm.NewSynthetic(c)
	var rest []safetensors.Out
	for name, shape := range c.Tensors() {
		n := 1
		for _, s := range shape {
			n *= s
		}
		rest = append(rest, safetensors.Out{Name: name, DType: "BF16", Shape: shape, Size: int64(2 * n), Data: &lazyBF16{name: name, syn: syn}})
	}
	write("model-rest.safetensors", rest)
	E, H, I := c.NumExperts, c.HiddenSize, c.Intermediate
	q8 := map[int]bool{20: true, 21: true, 22: true, 23: true}
	for l := range c.NumLayers {
		p := layerPrefix(l) + "mlp.experts."
		var outs []safetensors.Out
		for i, m := range []struct {
			values, scales, factor string
			rows, cols             int
		}{{gateUpValues, gateUpScales, gateUpFactor, 2 * I, H}, {downValues, downScales, downFactor, H, I}} {
			seed := uint64(l*2 + i)
			n := E * m.rows * m.cols
			if q8[l] {
				h := halfBits(1.0 / 4096)
				outs = append(outs,
					safetensors.Out{Name: p + m.values, DType: "I8", Shape: []int{E, m.rows, m.cols}, Size: int64(n), Data: randomBytes(seed, int64(n), nil)},
					safetensors.Out{Name: p + m.scales, DType: "U8", Shape: []int{E, m.rows, m.cols / 16}, Size: int64(n / 16), Data: repeat([]byte{byte(h), byte(h >> 8)}, int64(n/16))})
				continue
			}
			fb := make([]byte, 4*E)
			for e := range E {
				binary.LittleEndian.PutUint32(fb[4*e:], math.Float32bits(0.01))
			}
			outs = append(outs,
				safetensors.Out{Name: p + m.values, DType: "U8", Shape: []int{E, m.rows, m.cols / 2}, Size: int64(n / 2), Data: randomBytes(seed, int64(n/2), nil)},
				safetensors.Out{Name: p + m.scales, DType: "U8", Shape: []int{E, m.rows, m.cols / 16}, Size: int64(n / 16), Data: randomBytes(seed+100, int64(n/16), func(b byte) byte { return 0x28 + b&0x0f })},
				safetensors.Out{Name: p + m.factor, DType: "F32", Shape: []int{E}, Size: int64(len(fb)), Data: bytesReader(fb)})
		}
		write(fmt.Sprintf("model-layer-%02d.safetensors", l), outs)
	}
	idx, err := json.MarshalIndent(map[string]any{"metadata": map[string]any{"total_size": total}, "weight_map": weightMap}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), idx, 0o644); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("testdata/inkling-2-mini.config.json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]json.RawMessage
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	mark, _ := json.Marshal(derived{From: "synthetic", Q8Layers: []int{20, 21, 22, 23}})
	cfg[DeriveKey] = mark
	cb, _ := json.MarshalIndent(cfg, "", "  ")
	// config.json last: a directory with it is whole
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cb, 0o644); err != nil {
		t.Fatal(err)
	}
}

// lazyBF16 reads a synthetic tensor's values as bf16 when first read.
type lazyBF16 struct {
	name string
	syn  llm.Synthetic
	b    []byte
	off  int
}

func (l *lazyBF16) Read(p []byte) (int, error) {
	if l.b == nil {
		v, _, err := l.syn.Get(l.name)
		if err != nil {
			return 0, err
		}
		l.b = make([]byte, 2*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint16(l.b[2*i:], uint16(math.Float32bits(x)>>16))
		}
	}
	if l.off >= len(l.b) {
		l.b = []byte{} // done: the values' memory back
		return 0, io.EOF
	}
	n := copy(p, l.b[l.off:])
	l.off += n
	return n, nil
}

// randomBytes is n random bytes of seed, each through f when it is not nil.
func randomBytes(seed uint64, n int64, f func(byte) byte) io.Reader {
	var key [32]byte
	binary.LittleEndian.PutUint64(key[:], seed)
	r := rand.NewChaCha8(key)
	var src io.Reader = r
	if f != nil {
		src = mapReader{r, f}
	}
	return bufio.NewReaderSize(io.LimitReader(src, n), 1<<20)
}

type mapReader struct {
	r io.Reader
	f func(byte) byte
}

func (m mapReader) Read(p []byte) (int, error) {
	n, err := m.r.Read(p)
	for i := range p[:n] {
		p[i] = m.f(p[i])
	}
	return n, err
}

// repeat is b repeated to n bytes.
func repeat(b []byte, n int64) io.Reader {
	return io.LimitReader(&cycle{b: b}, n)
}

type cycle struct {
	b   []byte
	off int
}

func (c *cycle) Read(p []byte) (int, error) {
	for i := range p {
		p[i] = c.b[c.off]
		c.off = (c.off + 1) % len(c.b)
	}
	return len(p), nil
}

func bytesReader(b []byte) io.Reader { return &cycleOnce{b: b} }

type cycleOnce struct {
	b   []byte
	off int
}

func (c *cycleOnce) Read(p []byte) (int, error) {
	if c.off >= len(c.b) {
		return 0, io.EOF
	}
	n := copy(p, c.b[c.off:])
	c.off += n
	return n, nil
}

// halfBits is v's fp16 bits (a normal value).
func halfBits(v float32) uint16 {
	b := math.Float32bits(v)
	return uint16(b>>16)&0x8000 | uint16((int(b>>23&0xff)-127+15)<<10) | uint16(b>>13&0x3ff)
}
