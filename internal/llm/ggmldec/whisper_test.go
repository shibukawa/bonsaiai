package ggmldec

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/audiofile"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm/whisper"
)

// TestWhisperAgainstCPU encodes BONSAIAI_TEST_WHISPER_WAV with the GGUF in
// BONSAIAI_TEST_WHISPER_DIR (WriteWhisperGGUF's model.gguf) on HTP0 and on the CPU device, then
// decodes greedily on both from <|startoftranscript|><|en|><|transcribe|><|notimestamps|> (the
// CPU's tokens fed to both): every step's KL and top-1 agreement.
func TestWhisperAgainstCPU(t *testing.T) {
	dir, wav := os.Getenv("BONSAIAI_TEST_WHISPER_DIR"), os.Getenv("BONSAIAI_TEST_WHISPER_WAV")
	if dir == "" || wav == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_WHISPER_DIR, BONSAIAI_TEST_WHISPER_WAV or " + ggml.EnvDir + " not set")
	}
	raw, err := os.ReadFile(wav)
	if err != nil {
		t.Fatal(err)
	}
	samples, err := audiofile.Read(raw, whisper.SampleRate)
	if err != nil {
		t.Fatal(err)
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	open := func(name string) *Whisper {
		d, err := l.DeviceByName(name)
		if err != nil {
			t.Fatal(err)
		}
		be, err := l.Open(d)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { l.Close(be) })
		m, err := OpenWhisper(l, be, filepath.Join(dir, "model.gguf"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(m.Close)
		return m
	}
	h, c := open("HTP0"), open("CPU")
	mel := whisper.Features(samples, h.Cfg.MelBins)
	for _, m := range []*Whisper{h, c} {
		if err := m.Encode(mel); err != nil {
			t.Fatal(err)
		}
	}
	// large-v3's <|startoftranscript|>, <|en|>, <|transcribe|>, <|notimestamps|>
	toks := []int32{50258, 50259, 50360, 50364}
	var kl float64
	agree, steps := 0, 0
	var lh, lc []float32
	for i := 0; i < 64; i++ {
		var x int32
		if i < len(toks) {
			x = toks[i]
		} else {
			x = argmax(lc)
			if x == 50257 { // <|endoftext|>
				break
			}
		}
		if lh, err = h.Step(x); err != nil {
			t.Fatal(err)
		}
		if lc, err = c.Step(x); err != nil {
			t.Fatal(err)
		}
		if i >= len(toks)-1 {
			kl += klDiv(lc, lh)
			if argmax(lc) == argmax(lh) {
				agree++
			}
			steps++
		}
	}
	t.Logf("%d steps: mean KL(CPU || HTP0) %.4f, top-1 agree %d; encoder splits %d", steps, kl/float64(steps), agree, h.EncoderSplits())
}
