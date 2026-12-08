package music

import (
	"context"
	"math"
	"math/rand/v2"
	"os"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// On the Hexagon NPU (BONSAIAI_TEST_QNN; BONSAIAI_TEST_MRT_DIR: the model's folder, its programs
// for the HTP prepared there), SpectroStream's decoder gives the samples the CPU interpreter gives
// from the same programs, for codes at random: the error of the lowering (internal/qnn/qnnlower)
// and of the HTP's fp16 alone. With BONSAIAI_TEST_MRT_WAV (48 kHz stereo) the encoder's codes of
// that clip are compared too, level by level.
func TestSpectroStreamQNNAgainstCPU(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_MRT_DIR")
	if os.Getenv("BONSAIAI_TEST_QNN") == "" || dir == "" {
		t.Skip("BONSAIAI_TEST_QNN and BONSAIAI_TEST_MRT_DIR are not set")
	}
	ctx := context.Background()
	p, err := Prepare(ctx, Setup{Dir: dir, Repo: "google/magenta-realtime-2", Backend: llm.BackendQNN, Encoder: true})
	if err != nil {
		t.Fatal(err)
	}
	dev, _, err := llm.OpenDevice(ctx, llm.BackendQNN, "")
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	htp, err := Open(ctx, dev, p)
	if err != nil {
		t.Fatal(err)
	}
	defer htp.Close()
	cpu, err := Open(ctx, nil, p)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	rng := rand.New(rand.NewPCG(1, 2))
	codes := make([][]int, 101) // 4 s
	for f := range codes {
		codes[f] = make([]int, Codebooks)
		for i := range codes[f] {
			codes[f][i] = rng.IntN(CodebookSize)
		}
	}
	t0 := time.Now()
	got, err := htp.Decode(codes)
	if err != nil {
		t.Fatal(err)
	}
	took := time.Since(t0)
	want, err := cpu.Decode(codes)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("decoder: samples relative error %.3g (HTP %.2f s for %d frames)", relErr(got, want), took.Seconds(), len(codes))
	if e := relErr(got, want); e > 0.05 {
		t.Errorf("decoder: relative error %.3g, past fp16's", e)
	}
	wav := os.Getenv("BONSAIAI_TEST_MRT_WAV")
	if wav == "" {
		return
	}
	raw, err := os.ReadFile(wav)
	if err != nil {
		t.Fatal(err)
	}
	a, err := audiofile.Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	if a.Rate != 48000 || a.Channels != 2 {
		t.Fatalf("%s: %d Hz, %d channels (48 kHz stereo)", wav, a.Rate, a.Channels)
	}
	pcm := a.Samples
	gc, err := htp.EncodeAudio(pcm)
	if err != nil {
		t.Fatal(err)
	}
	wc, err := cpu.EncodeAudio(pcm)
	if err != nil {
		t.Fatal(err)
	}
	same := make([]int, Codebooks)
	for f := range wc {
		for i := range Codebooks {
			if gc[f][i] == wc[f][i] {
				same[i]++
			}
		}
	}
	t.Logf("encoder: %d frames, codes the same by level: %v", len(wc), same)
}

// On the Hexagon NPU (as TestSpectroStreamQNNAgainstCPU), MusicCoCa's style embeddings of texts
// (and of BONSAIAI_TEST_MRT_WAV's clip) are those of the CPU interpreter on the same programs: the
// cosine of the two. Their codes may differ from the third level on (docs/design/audio-models.md).
func TestMusicCoCaQNNAgainstCPU(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_MRT_DIR")
	if os.Getenv("BONSAIAI_TEST_QNN") == "" || dir == "" {
		t.Skip("BONSAIAI_TEST_QNN and BONSAIAI_TEST_MRT_DIR are not set")
	}
	ctx := context.Background()
	wav := os.Getenv("BONSAIAI_TEST_MRT_WAV")
	p, err := Prepare(ctx, Setup{Dir: dir, Repo: "google/magenta-realtime-2", Backend: llm.BackendQNN, Text: true, AudioStyle: wav != ""})
	if err != nil {
		t.Fatal(err)
	}
	dev, _, err := llm.OpenDevice(ctx, llm.BackendQNN, "")
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	htp, err := OpenStyler(ctx, dev, p)
	if err != nil {
		t.Fatal(err)
	}
	defer htp.Close()
	cpu, err := OpenStyler(ctx, nil, p)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	cosine := func(a, b []float32) float64 {
		var ab, aa, bb float64
		for i := range a {
			ab += float64(a[i]) * float64(b[i])
			aa += float64(a[i]) * float64(a[i])
			bb += float64(b[i]) * float64(b[i])
		}
		return ab / math.Sqrt(aa*bb)
	}
	for _, text := range []string{"disco funk", "jazz piano", "lo-fi hip hop with rain"} {
		g, err := htp.Text(text)
		if err != nil {
			t.Fatal(err)
		}
		w, err := cpu.Text(text)
		if err != nil {
			t.Fatal(err)
		}
		gt, _ := htp.Tokens(g)
		wt, _ := cpu.Tokens(w)
		t.Logf("%q: cosine %.7f, codes %v and %v", text, cosine(g, w), gt, wt)
		if c := cosine(g, w); c < 0.999 {
			t.Errorf("%q: cosine %.6f", text, c)
		}
	}
	if wav == "" {
		return
	}
	raw, err := os.ReadFile(wav)
	if err != nil {
		t.Fatal(err)
	}
	mono, err := audiofile.Read(raw, ClipRate)
	if err != nil {
		t.Fatal(err)
	}
	g, err := htp.Audio(mono)
	if err != nil {
		t.Fatal(err)
	}
	w, err := cpu.Audio(mono)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("the clip: cosine %.7f", cosine(g, w))
}
