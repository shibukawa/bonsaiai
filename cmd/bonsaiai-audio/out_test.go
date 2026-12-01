package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/audiofile"
)

// The sound written to a file of another extension than .wav is in that format, 48 kHz stereo.
func TestWriterFormats(t *testing.T) {
	for _, name := range []string{"a.wav", "a.flac", "a.mp3", "a.ogg"} {
		path := filepath.Join(t.TempDir(), name)
		w, err := newWAVWriter(path)
		if errors.Is(err, audiofile.ErrNoCodec) {
			continue // Opus without the system's codec
		} else if err != nil {
			t.Fatal(err)
		}
		w.gain = 1
		pcm := make([]float32, 2*4800) // a tenth of a second
		for i := range pcm {
			pcm[i] = 0.25
		}
		if err := w.write(pcm[:4800]); err != nil {
			t.Fatal(err)
		}
		if err := w.write(pcm[4800:]); err != nil {
			t.Fatal(err)
		}
		if err := w.close(); err != nil {
			t.Fatal(err)
		}
		data, _ := os.ReadFile(path)
		if got, want := audiofile.Format(data), audiofile.FormatOfPath(name); got != want {
			t.Fatalf("%s: written as %q", name, got)
		}
		a, err := audiofile.Decode(data)
		if err != nil || a.Channels != 2 || a.Seconds() < 0.09 || a.Seconds() > 0.2 {
			t.Errorf("%s: %d channels, %.3f s, %v", name, a.Channels, a.Seconds(), err)
		}
	}
}

func TestAudioPath(t *testing.T) {
	for p, want := range map[string]bool{"song.wav": true, "rec.WEBM": true, "memo.m4a": true, "a.mp3": true, "jazz": false, "lo-fi.txt": false} {
		if audioPath(p) != want {
			t.Errorf("audioPath(%q) = %v", p, !want)
		}
	}
}
