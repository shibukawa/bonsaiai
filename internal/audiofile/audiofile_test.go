package audiofile

import (
	"bytes"
	"errors"
	"math"
	"os"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/speechwire"
)

// sine is a second of a tone at rate.
func sine(freq float64, rate int) []float32 {
	x := make([]float32, rate)
	for i := range x {
		x[i] = float32(0.5 * math.Sin(2*math.Pi*freq*float64(i)/float64(rate)))
	}
	return x
}

// tone is the frequency of the strongest of a few candidates in x, by correlation.
func tone(x []float32, rate int) float64 {
	best, at := 0.0, 0.0
	for _, f := range []float64{220, 440, 880, 1000} {
		var re, im float64
		for i, v := range x {
			a := 2 * math.Pi * f * float64(i) / float64(rate)
			re += float64(v) * math.Cos(a)
			im += float64(v) * math.Sin(a)
		}
		if p := re*re + im*im; p > best {
			best, at = p, f
		}
	}
	return at
}

func TestFormat(t *testing.T) {
	var wav bytes.Buffer
	speechwire.WriteWAV(&wav, sine(440, 16000), 16000)
	for want, data := range map[string][]byte{
		WAV: wav.Bytes(), MP3: []byte("ID3\x04\x00rest"), FLAC: []byte("fLaC...."), Vorbis: []byte("OggS\x00\x02....vorbis"),
		Opus: []byte("OggS\x00\x02........OpusHead"), WebM: {0x1A, 0x45, 0xDF, 0xA3, 0x01}, M4A: []byte("\x00\x00\x00\x20ftypM4A "),
		Unknown: []byte("hello"),
	} {
		if got := Format(data); got != want {
			t.Errorf("Format(%q) = %q, want %q", data[:min(len(data), 12)], got, want)
		}
	}
	if Format([]byte{0xFF, 0xFB, 0x90, 0x00}) != MP3 {
		t.Error("an MP3 frame without ID3")
	}
	if Format([]byte{0xFF, 0xF1, 0x50, 0x80}) != ADTS || Format(append([]byte("ID3\x04\x00\x00\x00\x00\x00\x00"), 0xFF, 0xF9, 0x50)) != ADTS {
		t.Error("ADTS, with and without ID3")
	}
}

// MP3 written is read back as the same tone, at the rate asked.
func TestMP3(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteMP3(&buf, sine(440, 44100), 44100); err != nil {
		t.Fatal(err)
	}
	if Format(buf.Bytes()) != MP3 {
		t.Fatalf("written %q", buf.Bytes()[:4])
	}
	x, err := Read(buf.Bytes(), 16000)
	if err != nil {
		t.Fatal(err)
	}
	if n := len(x); n < 15000 || n > 18000 {
		t.Errorf("%d samples for a second at 16 kHz", n)
	}
	if f := tone(x, 16000); f != 440 {
		t.Errorf("tone %g", f)
	}
	// a rate MP3 does not take is resampled
	buf.Reset()
	if err := WriteMP3(&buf, sine(880, 44000), 44000); err != nil {
		t.Fatal(err)
	}
	if x, err := Read(buf.Bytes(), 16000); err != nil || tone(x, 16000) != 880 {
		t.Errorf("44000: %v", err)
	}
}

// FLAC written is read back as the 16 bit samples it holds.
func TestFLAC(t *testing.T) {
	x := sine(1000, 22050)
	var buf bytes.Buffer
	if err := WriteFLAC(&buf, x, 22050); err != nil {
		t.Fatal(err)
	}
	y, err := Read(buf.Bytes(), 22050)
	if err != nil {
		t.Fatal(err)
	}
	if len(y) != len(x) {
		t.Fatalf("%d samples, want %d", len(y), len(x))
	}
	for i := range x {
		if math.Abs(float64(x[i]-y[i])) > 1.0/32000 {
			t.Fatalf("sample %d: %g, want %g", i, y[i], x[i])
		}
	}
}

// testdata/vorbis.ogg is oggvorbis's test.ogg (github.com/jfreymuth/oggvorbis, MIT, (c) 2016
// Johann Freymuth): mono, 44.1 kHz.
func TestVorbis(t *testing.T) {
	data, err := os.ReadFile("testdata/vorbis.ogg")
	if err != nil {
		t.Fatal(err)
	}
	x, err := Read(data, 16000)
	if err != nil || len(x) == 0 {
		t.Fatalf("%d samples, %v", len(x), err)
	}
	var peak float32
	for _, v := range x {
		peak = max(peak, v, -v)
	}
	if peak == 0 || peak > 1.01 {
		t.Errorf("peak %g", peak)
	}
}

// What is no audio file is refused; a broken file of a format read is an error of its own.
func TestNotRead(t *testing.T) {
	if _, err := Read([]byte("hello"), 16000); !errors.Is(err, ErrFormat) {
		t.Errorf("hello: %v", err)
	}
	for _, data := range [][]byte{{0x1A, 0x45, 0xDF, 0xA3, 0x01}, []byte("\x00\x00\x00\x20ftypM4A ")} {
		if _, err := Read(data, 16000); err == nil || errors.Is(err, ErrFormat) {
			t.Errorf("%q: %v", data, err)
		}
	}
}
