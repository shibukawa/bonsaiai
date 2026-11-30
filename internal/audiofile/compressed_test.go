package audiofile

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// skipNoCodec skips a test on a machine without the platform's codec.
func skipNoCodec(t *testing.T, err error) {
	t.Helper()
	if errors.Is(err, ErrNoCodec) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
}

// checkTone reads a file back and checks its length and its tone.
func checkTone(t *testing.T, data []byte, want string, freq float64) {
	t.Helper()
	if f := Format(data); f != want {
		t.Fatalf("written %q, read as %q", data[:min(len(data), 8)], f)
	}
	x, err := Read(data, 16000)
	skipNoCodec(t, err)
	if n := len(x); n < 15000 || n > 18000 {
		t.Errorf("%s: %d samples for a second at 16 kHz", want, n)
	}
	if f := tone(x, 16000); f != freq {
		t.Errorf("%s: tone %g, want %g", want, f, freq)
	}
}

func TestOpus(t *testing.T) {
	var buf bytes.Buffer
	skipNoCodec(t, WriteOpus(&buf, sine(440, 44100), 44100))
	checkTone(t, buf.Bytes(), Opus, 440)
}

func TestAAC(t *testing.T) {
	var buf bytes.Buffer
	skipNoCodec(t, WriteAAC(&buf, sine(880, 44100), 44100))
	checkTone(t, buf.Bytes(), ADTS, 880)
}

// twoTones is a second of stereo: 440 Hz on the left, 880 Hz on the right.
func twoTones(rate int) Audio {
	l, r := sine(440, rate), sine(880, rate)
	return Audio{Samples: interleave([][]float32{l, r}), Rate: rate, Channels: 2}
}

// Every format written keeps the two channels apart: written to a file (M4A and WebM seek), read
// back with Decode.
func TestStereo(t *testing.T) {
	for _, f := range []string{WAV, MP3, FLAC, Opus, ADTS, M4A, WebM} {
		t.Run(f, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "a."+f)
			out, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			err = Write(out, f, twoTones(48000))
			out.Close()
			skipNoCodec(t, err)
			data, _ := os.ReadFile(path)
			if got := Format(data); got != f {
				t.Fatalf("written as %q", got)
			}
			a, err := Decode(data)
			if err != nil {
				t.Fatal(err)
			}
			if a.Channels != 2 || a.Seconds() < 0.9 || a.Seconds() > 1.2 {
				t.Fatalf("%d channels, %.2f s", a.Channels, a.Seconds())
			}
			chs := Channels(a)
			if l, r := tone(chs[0], a.Rate), tone(chs[1], a.Rate); l != 440 || r != 880 {
				t.Errorf("left %g, right %g", l, r)
			}
		})
	}
}

func TestFormatOfPath(t *testing.T) {
	for path, want := range map[string]string{"a.wav": WAV, "b.MP3": MP3, "c.flac": FLAC, "d.ogg": Opus, "e.opus": Opus,
		"f.aac": ADTS, "g.m4a": M4A, "h.webm": WebM, "i": WAV, "-": WAV} {
		if got := FormatOfPath(path); got != want {
			t.Errorf("%s: %q, want %q", path, got, want)
		}
	}
}

// Write leaves the writer open, whatever the format's encoder or muxer does: the caller closes it.
func TestWriteLeavesOpen(t *testing.T) {
	for _, f := range []string{WAV, MP3, FLAC, Opus, ADTS, M4A, WebM} {
		out, err := os.Create(filepath.Join(t.TempDir(), "a."+f))
		if err != nil {
			t.Fatal(err)
		}
		err = Write(out, f, Audio{Samples: sine(440, 48000), Rate: 48000, Channels: 1})
		if errors.Is(err, ErrNoCodec) {
			out.Close()
			continue
		} else if err != nil {
			t.Fatal(err)
		}
		if err := out.Close(); err != nil {
			t.Errorf("%s: the file was closed: %v", f, err)
		}
	}
}
