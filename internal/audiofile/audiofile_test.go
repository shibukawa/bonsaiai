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

// MP3 written is read back as the clip it was written from: its tone, its rate, its channels and
// the number of its samples (the Info frame written says what the encoder added).
func TestMP3(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteMP3(&buf, sine(440, 44100), 44100); err != nil {
		t.Fatal(err)
	}
	if Format(buf.Bytes()) != MP3 {
		t.Fatalf("written %q", buf.Bytes()[:4])
	}
	// a mono clip is written as mono frames (the header's channel mode 3), at 64 kbit/s
	if mode := buf.Bytes()[3] >> 6; mode != 3 {
		t.Errorf("a mono clip's channel mode %d", mode)
	}
	if n := buf.Len(); n < 7000 || n > 9500 {
		t.Errorf("%d bytes for a second of mono", n)
	}
	a, err := Decode(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if a.Channels != 1 || a.Rate != 44100 || len(a.Samples) != 44100 {
		t.Errorf("read back %d samples in %d channels at %d Hz, of 44100 in 1 at 44100", len(a.Samples), a.Channels, a.Rate)
	}
	x, err := Read(buf.Bytes(), 16000)
	if err != nil {
		t.Fatal(err)
	}
	if n := len(x); n < 15990 || n > 16010 {
		t.Errorf("%d samples for a second at 16 kHz", n)
	}
	if f := tone(x, 16000); f != 440 {
		t.Errorf("tone %g", f)
	}
	// every rate MP3 takes is kept (12 kHz and below are MPEG 2.5's); another is resampled to 24 kHz
	for _, rate := range []int{48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 44000} {
		want := rate
		if rate == 44000 {
			want = 24000
		}
		buf.Reset()
		if err := WriteMP3(&buf, sine(880, rate), rate); err != nil {
			t.Errorf("%d: %v", rate, err)
			continue
		}
		a, err := Decode(buf.Bytes())
		if err != nil || a.Rate != want || a.Channels != 1 || len(a.Samples) != want {
			t.Errorf("%d: read back %d samples in %d channels at %d Hz, %v", rate, len(a.Samples), a.Channels, a.Rate, err)
			continue
		}
		if f := tone(a.Samples, a.Rate); f != 880 {
			t.Errorf("%d: tone %g", rate, f)
		}
	}
	// a stereo clip keeps its two channels, at 8 kHz too (64 kbit/s in all there)
	for _, rate := range []int{48000, 8000} {
		l, r := sine(440, rate), sine(880, rate)
		st := make([]float32, 2*len(l))
		for i := range l {
			st[2*i], st[2*i+1] = l[i], r[i]
		}
		buf.Reset()
		if err := Write(&buf, MP3, Audio{Samples: st, Rate: rate, Channels: 2}); err != nil {
			t.Fatal(err)
		}
		if mode := buf.Bytes()[3] >> 6; mode == 3 {
			t.Errorf("%d: a stereo clip written as mono", rate)
		}
		a, err := Decode(buf.Bytes())
		if err != nil || a.Channels != 2 || a.Rate != rate || len(a.Samples) != 2*rate {
			t.Fatalf("%d: stereo read back as %d samples in %d channels at %d Hz, %v", rate, len(a.Samples), a.Channels, a.Rate, err)
		}
		chs := Channels(a)
		if fl, fr := tone(chs[0], rate), tone(chs[1], rate); fl != 440 || fr != 880 {
			t.Errorf("%d: stereo tones %g and %g", rate, fl, fr)
		}
	}
	// no samples: nothing is written
	buf.Reset()
	if err := WriteMP3(&buf, nil, 24000); err != nil || buf.Len() != 0 {
		t.Errorf("no samples: %d bytes, %v", buf.Len(), err)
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
