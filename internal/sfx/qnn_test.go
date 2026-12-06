package sfx

import (
	"cmp"
	"context"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// TestWriteDACStage writes stage BONSAIAI_TEST_DAC_STAGE of the decoder over BONSAIAI_TEST_DAC_IN
// frames (its own when not set) for backend BONSAIAI_TEST_DAC_BACKEND (qnn) into
// BONSAIAI_TEST_DAC_OUT, from the checkpoint in BONSAIAI_TEST_SFX_DIR: a stage of another size,
// for timing its compile and its runs on an NPU (internal/qnn/qnnlower TestProgramParts).
func TestWriteDACStage(t *testing.T) {
	dir, out := os.Getenv("BONSAIAI_TEST_SFX_DIR"), os.Getenv("BONSAIAI_TEST_DAC_OUT")
	if dir == "" || out == "" {
		t.Skip("BONSAIAI_TEST_SFX_DIR and BONSAIAI_TEST_DAC_OUT are not set")
	}
	i, _ := strconv.Atoi(os.Getenv("BONSAIAI_TEST_DAC_STAGE"))
	s := DACStages()[i]
	if n, err := strconv.Atoi(os.Getenv("BONSAIAI_TEST_DAC_IN")); err == nil {
		s.In = n
	}
	backend := os.Getenv("BONSAIAI_TEST_DAC_BACKEND")
	if backend == "" {
		backend = llm.BackendQNN
	}
	w, err := OpenWeights([]string{filepath.Join(dir, "vae", "vae_128d_48k.pth")}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	if _, err := llm.WritePart(out, s.Part(), w, llm.Options{Backend: backend, Format: "fp16"}, nil); err != nil {
		t.Fatal(err)
	}
	t.Logf("stage %d over %d frames: %s", i, s.In, out)
}

// TestWriteDiTGroup writes the DiT's group of BONSAIAI_TEST_DIT_GROUP blocks (5) from block
// BONSAIAI_TEST_DIT_FIRST (0) over BONSAIAI_TEST_DIT_FRAMES latents (Frames) in
// BONSAIAI_TEST_SFX_DIT_FORMAT (int8) for the Hexagon NPU into BONSAIAI_TEST_DIT_OUT, from the
// checkpoint in BONSAIAI_TEST_SFX_DIR: a group of another window, for timing its compile and its
// runs (internal/qnn/qnnlower TestProgramParts).
func TestWriteDiTGroup(t *testing.T) {
	dir, out := os.Getenv("BONSAIAI_TEST_SFX_DIR"), os.Getenv("BONSAIAI_TEST_DIT_OUT")
	if dir == "" || out == "" {
		t.Skip("BONSAIAI_TEST_SFX_DIR and BONSAIAI_TEST_DIT_OUT are not set")
	}
	atoi := func(key string, def int) int {
		if n, err := strconv.Atoi(os.Getenv(key)); err == nil {
			return n
		}
		return def
	}
	first, group, frames := atoi("BONSAIAI_TEST_DIT_FIRST", 0), atoi("BONSAIAI_TEST_DIT_GROUP", 5), atoi("BONSAIAI_TEST_DIT_FRAMES", Frames)
	w := ditWeights(t, dir)
	defer w.Close()
	format := cmp.Or(os.Getenv("BONSAIAI_TEST_SFX_DIT_FORMAT"), "int8")
	if _, err := llm.WritePart(out, Blocks(first, group, frames), w, llm.Options{Backend: llm.BackendQNN, Format: format}, nil); err != nil {
		t.Fatal(err)
	}
	t.Logf("blocks %d to %d over %d frames (%s): %s", first, first+group-1, frames, format, out)
}

// TestDiTScaledQueries: a DiT block written for the Hexagon NPU (its queries carrying the
// attention's scale, scaledQueries, and the feed-forward's GELU exact, exactGELU) gives the
// values of the Core ML block on the CPU interpreter, for the same inputs (BONSAIAI_TEST_SFX_DIR:
// the checkpoint): 0.000136 (the queries' scale alone 4.6e-6; without it 0.238). With
// BONSAIAI_TEST_SFX_DIT_FORMAT=int8 the Hexagon NPU's block in the recipe's int8.
func TestDiTScaledQueries(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_SFX_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_SFX_DIR is not set")
	}
	w := ditWeights(t, dir)
	defer w.Close()
	ctx := context.Background()
	var outs [][]float32
	rng := rand.New(rand.NewPCG(1, 2))
	in := map[string][]float32{}
	for _, backend := range []string{llm.BackendCoreML, llm.BackendQNN} {
		path := filepath.Join(t.TempDir(), "blocks.mlpackage")
		format := "fp16"
		if backend == llm.BackendQNN {
			format = cmp.Or(os.Getenv("BONSAIAI_TEST_SFX_DIT_FORMAT"), "fp16") // the recipe's int8 against fp16
		}
		if _, err := llm.WritePart(path, Blocks(0, 1, Frames), w, llm.Options{Backend: backend, Format: format}, nil); err != nil {
			t.Fatal(err)
		}
		p, err := runner.Open(ctx, nil, path)
		if err != nil {
			t.Fatal(err)
		}
		if len(in) == 0 {
			for name, sh := range p.Inputs() {
				n := 1
				for _, d := range sh {
					n *= d
				}
				v := make([]float32, n)
				for i := range v {
					v[i] = float32(rng.NormFloat64() * 0.5)
				}
				in[name] = v
			}
		}
		y, err := p.Run(ctx, in)
		if err != nil {
			t.Fatal(err)
		}
		outs = append(outs, append([]float32(nil), y...))
		p.Close()
	}
	e := relRMS(outs[1], outs[0])
	t.Logf("the Hexagon NPU's block against Core ML's: %.3g", e)
	limit := 5e-3
	if os.Getenv("BONSAIAI_TEST_SFX_DIT_FORMAT") == "int8" {
		limit = 1e-2 // 0.00523: a lut8 block's loss on the Neural Engine, about
	}
	if e > limit {
		t.Errorf("relative error %.3g", e)
	}
}

// TestWindowPrograms: programs of a window each (Paths.Windows, the Hexagon NPU's) make up to
// the longest window's seconds, over the shortest window that holds the sound.
func TestWindowPrograms(t *testing.T) {
	if !windowPrograms[llm.BackendQNN] {
		t.Fatal("the Hexagon NPU's DiT does not run its windows in programs of their own")
	}
	g := &Generator{p: Paths{Blocks: []string{"a"}, Frames: Lengths, Windows: map[int][]string{2 * Frames: {"b"}}}}
	if s := g.MaxSeconds(); s != 60 {
		t.Errorf("MaxSeconds %d, want 60", s)
	}
	if n := g.FramesFor(45); n != 2*Frames {
		t.Errorf("45 s over %d frames, want %d", n, 2*Frames)
	}
	if n := g.FramesFor(10); n != Frames {
		t.Errorf("10 s over %d frames, want %d", n, Frames)
	}
	if k := windowKind(5, 3000); k != "dit-blocks-5-f3000" {
		t.Errorf("windowKind %s", k)
	}
}
