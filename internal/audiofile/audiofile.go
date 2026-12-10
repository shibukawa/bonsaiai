// Package audiofile reads and writes the audio files the cloud's APIs and the commands take and
// give: WAV, MP3, FLAC and Ogg Vorbis in Go alone, and the browsers' and phones' compressed
// formats, Opus in WebM or Ogg and AAC in M4A or ADTS, with the platform's codecs
// (compressed.go).
//
// Decode reads a file as it is (its channels and rate), Read as mono at a rate; Write writes one
// in a format (WAV, MP3, FLAC; Ogg Opus, ADTS, M4A, WebM with the codecs), FormatOfPath names the
// format of a file name's extension. Format names a file by its first bytes, so that a refusal
// says what was sent.
package audiofile

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"strings"

	"github.com/jfreymuth/oggvorbis"
	"github.com/mewkiz/flac"
	"github.com/mewkiz/flac/frame"
	"github.com/mewkiz/flac/meta"
	"github.com/shibukawa/bonsaiai/internal/soundwire"
	"github.com/shibukawa/bonsaiai/internal/speechwire"
	"github.com/shibukawa/go-mp3"
)

// The formats Format names.
const (
	WAV     = "wav"
	MP3     = "mp3"
	FLAC    = "flac"
	Vorbis  = "ogg"  // Ogg Vorbis (read only)
	Opus    = "opus" // Ogg Opus (Firefox's recordings)
	WebM    = "webm" // WebM or Matroska (Chrome's recordings, Opus)
	M4A     = "m4a"  // MP4 or M4A (AAC: Safari's recordings, an iPhone's voice memos)
	ADTS    = "aac"  // AAC in ADTS (.aac)
	Unknown = ""
)

// Audio is a clip: interleaved samples in [-1, 1].
type Audio struct {
	Samples  []float32
	Rate     int
	Channels int
}

// Seconds is how long the clip lasts.
func (a Audio) Seconds() float64 {
	return float64(len(a.Samples)) / float64(max(a.Channels, 1)) / float64(max(a.Rate, 1))
}

// Format is the format of an audio file by its first bytes.
func Format(data []byte) string {
	switch {
	case len(data) >= 12 && string(data[:4]) == "RIFF" && string(data[8:12]) == "WAVE":
		return WAV
	case len(data) >= 4 && string(data[:4]) == "fLaC":
		return FLAC
	case len(data) >= 4 && string(data[:4]) == "OggS":
		if bytes.Contains(data[:min(len(data), 200)], []byte("OpusHead")) {
			return Opus
		}
		return Vorbis
	case len(data) >= 4 && data[0] == 0x1A && data[1] == 0x45 && data[2] == 0xDF && data[3] == 0xA3:
		return WebM
	case len(data) >= 8 && string(data[4:8]) == "ftyp":
		return M4A
	}
	// MP3 and ADTS both start with the frame sync (after an ID3 tag, when there is one); ADTS's
	// layer bits are 00, MP3's are not
	b := data
	if len(b) >= 3 && string(b[:3]) == "ID3" {
		if len(b) < 10 {
			return MP3 // the start of a tag: MP3's, as a rule
		}
		size := 10 + int(b[6]&0x7F)<<21 | int(b[7]&0x7F)<<14 | int(b[8]&0x7F)<<7 | int(b[9]&0x7F)
		if size >= len(b) {
			return MP3 // a tag alone: MP3's, as a rule
		}
		b = b[size:]
	}
	switch {
	case len(b) >= 2 && b[0] == 0xFF && b[1]&0xF6 == 0xF0:
		return ADTS
	case len(b) >= 2 && b[0] == 0xFF && b[1]&0xE0 == 0xE0:
		return MP3
	}
	return Unknown
}

// FormatOfPath is the format a file name's extension asks for: .wav, .mp3, .flac, .ogg and
// .opus (Ogg Opus: Vorbis is not written), .aac, .m4a and .mp4, .webm; WAV for any other.
func FormatOfPath(path string) string {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".mp3":
		return MP3
	case ".flac":
		return FLAC
	case ".ogg", ".oga", ".opus":
		return Opus
	case ".aac":
		return ADTS
	case ".m4a", ".mp4":
		return M4A
	case ".webm", ".weba", ".mka":
		return WebM
	}
	return WAV
}

// ErrFormat is Read's error for a format it does not read.
var ErrFormat = errors.New("audiofile: not a format read here (WAV, MP3, FLAC, Ogg Vorbis or Opus, WebM, M4A, AAC)")

// Decode reads an audio file of a format it reads (WAV, MP3, FLAC, Ogg Vorbis; Ogg Opus, WebM,
// M4A and ADTS with the platform's codecs, ErrNoCodec without) as it is: its channels, its rate.
func Decode(data []byte) (Audio, error) {
	switch f := Format(data); f {
	case WAV:
		chs, rate, err := soundwire.DecodeWAV(data)
		if err != nil {
			return Audio{}, err
		}
		return Audio{Samples: interleave(chs), Rate: rate, Channels: len(chs)}, nil
	case MP3:
		return readMP3(data)
	case FLAC:
		return readFLAC(data)
	case Vorbis:
		return readVorbis(data)
	case Opus, WebM, M4A, ADTS:
		return readCompressed(data, f)
	}
	return Audio{}, ErrFormat
}

// Read decodes an audio file as Decode does, into mono samples at rate samples a second: its
// channels averaged, resampled.
func Read(data []byte, rate int) ([]float32, error) {
	if Format(data) == WAV {
		return speechwire.ReadWAVAt(data, rate)
	}
	a, err := Decode(data)
	if err != nil {
		return nil, err
	}
	return speechwire.Resample(Mono(a), a.Rate, rate), nil
}

// Mono averages a clip's channels.
func Mono(a Audio) []float32 {
	return mono(a.Samples, a.Channels)
}

func mono(x []float32, channels int) []float32 {
	if channels <= 1 {
		return x
	}
	out := make([]float32, len(x)/channels)
	for i := range out {
		var s float32
		for c := range channels {
			s += x[i*channels+c]
		}
		out[i] = s / float32(channels)
	}
	return out
}

// Channels are a clip's samples, a slice a channel.
func Channels(a Audio) [][]float32 {
	n := max(a.Channels, 1)
	out := make([][]float32, n)
	frames := len(a.Samples) / n
	for c := range out {
		out[c] = make([]float32, frames)
		for i := range frames {
			out[c][i] = a.Samples[i*n+c]
		}
	}
	return out
}

// interleave puts channels' samples in one slice.
func interleave(chs [][]float32) []float32 {
	if len(chs) == 1 {
		return chs[0]
	}
	n := 0
	for _, c := range chs {
		n = max(n, len(c))
	}
	out := make([]float32, n*len(chs))
	for c, ch := range chs {
		for i, v := range ch {
			out[i*len(chs)+c] = v
		}
	}
	return out
}

// stereo is a clip's samples in two channels: mono doubled, more than two mixed down to their
// first two.
func stereo(a Audio) []float32 {
	switch a.Channels {
	case 2:
		return a.Samples
	case 0, 1:
		out := make([]float32, 2*len(a.Samples))
		for i, v := range a.Samples {
			out[2*i], out[2*i+1] = v, v
		}
		return out
	}
	frames := len(a.Samples) / a.Channels
	out := make([]float32, 2*frames)
	for i := range frames {
		out[2*i], out[2*i+1] = a.Samples[i*a.Channels], a.Samples[i*a.Channels+1]
	}
	return out
}

// readMP3 decodes MP3 in the channels it has. What its encoder added at its start and its end (the
// delay, the last frame's padding) is left out when its Info frame says how much, as the files
// written here do: such a clip has the samples it was written from, no more.
func readMP3(data []byte) (Audio, error) {
	d, err := mp3.NewDecoderWithOptions(bytes.NewReader(data), &mp3.DecoderOptions{KeepChannelCount: true})
	if err != nil {
		return Audio{}, fmt.Errorf("audiofile: mp3: %w", err)
	}
	var x []float32
	if n := d.Length(); n > 0 {
		x = make([]float32, 0, n/2) // Length counts the bytes of 16 bit samples
	}
	buf := make([]float32, 1<<15)
	for {
		n, err := d.ReadFloat32(buf)
		x = append(x, buf[:n]...)
		if err == io.EOF {
			break
		} else if err != nil {
			return Audio{}, fmt.Errorf("audiofile: mp3: %w", err)
		}
	}
	return Audio{Samples: x, Rate: d.SampleRate(), Channels: d.ChannelCount()}, nil
}

// readFLAC decodes FLAC.
func readFLAC(data []byte) (Audio, error) {
	s, err := flac.New(bytes.NewReader(data))
	if err != nil {
		return Audio{}, fmt.Errorf("audiofile: flac: %w", err)
	}
	defer s.Close()
	scale := float32(math.Ldexp(1, int(s.Info.BitsPerSample)-1))
	channels := int(s.Info.NChannels)
	var out []float32
	for {
		f, err := s.ParseNext()
		if err == io.EOF {
			break
		} else if err != nil {
			return Audio{}, fmt.Errorf("audiofile: flac: %w", err)
		}
		for i := range int(f.BlockSize) {
			for _, sub := range f.Subframes {
				out = append(out, float32(sub.Samples[i])/scale)
			}
		}
	}
	return Audio{Samples: out, Rate: int(s.Info.SampleRate), Channels: channels}, nil
}

// readVorbis decodes Ogg Vorbis.
func readVorbis(data []byte) (Audio, error) {
	x, f, err := oggvorbis.ReadAll(bytes.NewReader(data))
	if err != nil {
		return Audio{}, fmt.Errorf("audiofile: ogg vorbis: %w", err)
	}
	return Audio{Samples: x, Rate: f.SampleRate, Channels: f.Channels}, nil
}

// pcm16 are samples in [-1, 1] as 16 bit integers.
func pcm16(x []float32) []int16 {
	out := make([]int16, len(x))
	for i, v := range x {
		out[i] = int16(math.Round(float64(max(-1, min(1, v))) * 32767))
	}
	return out
}

// writerOnly and writeSeekerOnly hide a writer's Close from the encoders and muxers that close
// what they are given (mewkiz/flac's): the caller closes its file.
type writerOnly struct{ io.Writer }

type writeSeekerOnly struct{ io.WriteSeeker }

// Write writes a clip in a format: WAV, MP3, FLAC; Ogg Opus, ADTS, M4A and WebM with the
// platform's codecs (ErrNoCodec without). M4A and WebM want w to seek (a file). w is not closed.
func Write(w io.Writer, format string, a Audio) error {
	if a.Channels < 1 {
		a.Channels = 1
	}
	if ws, ok := w.(io.WriteSeeker); ok {
		w = writeSeekerOnly{ws}
	} else {
		w = writerOnly{w}
	}
	switch format {
	case WAV:
		return speechwire.WriteWAVChannels(w, a.Samples, a.Rate, a.Channels)
	case MP3:
		return writeMP3(w, a)
	case FLAC:
		return writeFLAC(w, a)
	case Opus, ADTS, M4A, WebM:
		return writeCompressed(w, format, a)
	}
	return fmt.Errorf("%w: %q is not written", ErrFormat, format)
}

// WriteMP3 writes mono samples in [-1, 1] as MP3 (Write).
func WriteMP3(w io.Writer, x []float32, rate int) error {
	return Write(w, MP3, Audio{Samples: x, Rate: rate, Channels: 1})
}

// WriteFLAC writes mono samples in [-1, 1] as 16 bit FLAC (Write).
func WriteFLAC(w io.Writer, x []float32, rate int) error {
	return Write(w, FLAC, Audio{Samples: x, Rate: rate, Channels: 1})
}

// mp3Rates are the rates MP3 (MPEG 1, 2 and 2.5 layer III) takes.
var mp3Rates = []int{48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000}

// writeMP3 writes a clip as MP3 at 64 kbit/s a channel (MPEG 2.5's rates, 12 kHz and below, take
// no more than 64 kbit/s in all): mono as mono, the others as stereo (more than two channels mixed
// down to their first two). A rate MP3 does not take is resampled to 24 kHz. An Info frame at the
// start says what the encoder added, so that a decoder that reads it (readMP3, FFmpeg) gives the
// clip's samples back with nothing before or after them.
func writeMP3(w io.Writer, a Audio) error {
	n := 2
	if a.Channels <= 1 {
		n = 1
	} else {
		a = Audio{Samples: stereo(a), Rate: a.Rate, Channels: 2}
	}
	x, rate := a.Samples, a.Rate
	ok := false
	for _, r := range mp3Rates {
		ok = ok || r == rate
	}
	if !ok {
		chs := Channels(Audio{Samples: x, Rate: rate, Channels: n})
		for c := range chs {
			chs[c] = speechwire.Resample(chs[c], rate, 24000)
		}
		x, rate = interleave(chs), 24000
	}
	if len(x) == 0 {
		return nil // the encoder writes nothing for no samples
	}
	bitrate := 64000 * n
	if rate <= 12000 {
		bitrate = 64000
	}
	// the length is given, so the Info frame is whole before the first frame and w need not seek
	enc, err := mp3.NewEncoder(w, &mp3.EncoderOptions{SampleRate: rate, ChannelCount: n, Bitrate: bitrate,
		InfoFrame: true, TotalSamples: int64(len(x) / n)})
	if err != nil {
		return fmt.Errorf("audiofile: mp3: %w", err)
	}
	if _, err := enc.WriteFloat32(x[:len(x)/n*n]); err != nil {
		return fmt.Errorf("audiofile: mp3: %w", err)
	}
	// Close ends the stream; it does not close w
	if err := enc.Close(); err != nil {
		return fmt.Errorf("audiofile: mp3: %w", err)
	}
	return nil
}

// writeFLAC writes a clip as 16 bit FLAC (up to 2 channels; more are mixed down to their first
// two).
func writeFLAC(w io.Writer, a Audio) error {
	if a.Channels > 2 {
		a = Audio{Samples: stereo(a), Rate: a.Rate, Channels: 2}
	}
	n := a.Channels
	enc, err := flac.NewEncoder(w, &meta.StreamInfo{BlockSizeMin: 4096, BlockSizeMax: 4096, SampleRate: uint32(a.Rate),
		NChannels: uint8(n), BitsPerSample: 16, NSamples: uint64(len(a.Samples) / n)})
	if err != nil {
		return err
	}
	layout := frame.ChannelsMono
	if n == 2 {
		layout = frame.ChannelsLR
	}
	s := pcm16(a.Samples)
	frames := len(s) / n
	for i := 0; i < frames; i += 4096 {
		size := min(4096, frames-i)
		subs := make([]*frame.Subframe, n)
		for c := range n {
			samples := make([]int32, size)
			for j := range size {
				samples[j] = int32(s[(i+j)*n+c])
			}
			subs[c] = &frame.Subframe{SubHeader: frame.SubHeader{Pred: frame.PredVerbatim}, NSamples: size, Samples: samples}
		}
		f := &frame.Frame{Header: frame.Header{HasFixedBlockSize: true, BlockSize: uint16(size), SampleRate: uint32(a.Rate),
			Channels: layout, BitsPerSample: 16}, Subframes: subs}
		if err := enc.WriteFrame(f); err != nil {
			return err
		}
	}
	return enc.Close()
}
