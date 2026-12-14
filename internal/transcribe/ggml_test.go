package transcribe

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/llm/whisper"
)

// TestGGMLWhisper converts the Whisper checkpoint in BONSAIAI_TEST_WHISPER_DIR (config.json,
// generation_config.json, model.safetensors) to a GGUF beside it unless it is there, and
// transcribes BONSAIAI_TEST_WHISPER_WAV on HTP0 (BONSAIAI_DEV=ggml.device=CPU: the CPU device),
// with BONSAIAI_TEST_WHISPER_TOKENIZER.
func TestGGMLWhisper(t *testing.T) {
	dir, wav, tok := os.Getenv("BONSAIAI_TEST_WHISPER_DIR"), os.Getenv("BONSAIAI_TEST_WHISPER_WAV"), os.Getenv("BONSAIAI_TEST_WHISPER_TOKENIZER")
	if dir == "" || wav == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_WHISPER_DIR, BONSAIAI_TEST_WHISPER_WAV or " + ggml.EnvDir + " not set")
	}
	if _, err := os.Stat(filepath.Join(dir, GGMLFile)); err != nil {
		t0 := time.Now()
		if err := ggmldec.WriteWhisperGGUF(dir, filepath.Join(dir, GGMLFile)); err != nil {
			t.Fatal(err)
		}
		t.Logf("converted in %v", time.Since(t0))
	}
	raw, err := os.ReadFile(wav)
	if err != nil {
		t.Fatal(err)
	}
	samples, err := audiofile.Read(raw, whisper.SampleRate)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := LoadGGML(context.Background(), dir, tok)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	for i := range 2 {
		p := tr.p.(*ggmlPrograms)
		p.m.EncodeTime, p.m.StepTime, p.m.Steps = 0, 0, 0
		t0 := time.Now()
		res, err := tr.Transcribe(context.Background(), samples, Options{})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("run %d: %q in %v (%.1f s of audio): encode %v, %d steps %v (%.0f tokens/s); splits %d / %d", i, res.Text, time.Since(t0),
			float64(len(samples))/whisper.SampleRate, p.m.EncodeTime, p.m.Steps, p.m.StepTime, float64(p.m.Steps)/p.m.StepTime.Seconds(),
			p.m.EncoderSplits(), p.m.DecoderSplits())
	}
}
