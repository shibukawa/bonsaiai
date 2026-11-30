package audiofile

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/hwmediacodec/audiocodec"
	"github.com/shibukawa/hwmediacodec/mediaformat"
	"github.com/shibukawa/hwmediacodec/mediaformat/mp4"
	"github.com/shibukawa/hwmediacodec/mediaformat/webm"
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

// packets encodes a second of a tone with the codec, for a container of a test.
func packets(t *testing.T, c audiocodec.Codec, freq float64, rate int) (mediaformat.AudioFormat, []mediaformat.Packet) {
	t.Helper()
	var f mediaformat.AudioFormat
	var out []mediaformat.Packet
	err := encode(c, sine(freq, rate), rate, []int{rate}, func(af mediaformat.AudioFormat, ps []audiocodec.Packet) error {
		f = af
		for _, p := range ps {
			out = append(out, mediaformat.Packet(p))
		}
		return nil
	})
	skipNoCodec(t, noCodec(c, err))
	return f, out
}

// A WebM of Opus, as Chrome records.
func TestWebM(t *testing.T) {
	f, ps := packets(t, audiocodec.Opus, 440, 48000)
	path := filepath.Join(t.TempDir(), "a.webm")
	m, err := webm.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	w, err := m.AddAudioTrack(f, uint32(f.SampleRate))
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range ps {
		if err := w.WritePacket(p); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(path)
	checkTone(t, data, WebM, 440)
}

// An M4A of AAC, as Safari and an iPhone record.
func TestM4A(t *testing.T) {
	f, ps := packets(t, audiocodec.AAC, 880, 44100)
	path := filepath.Join(t.TempDir(), "a.m4a")
	m, err := mp4.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	w, err := m.AddAudioTrack(f, uint32(f.SampleRate))
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range ps {
		if err := w.WritePacket(p); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(path)
	checkTone(t, data, M4A, 880)
}
