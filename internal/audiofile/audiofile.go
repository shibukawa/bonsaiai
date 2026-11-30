// Package audiofile reads and writes the audio files the cloud's APIs take and give: WAV, MP3,
// FLAC and Ogg Vorbis in Go alone, in (Read) and MP3 and FLAC out (WriteMP3, WriteFLAC; WAV is
// speechwire's); and the browsers' and phones' compressed formats, Opus in WebM or Ogg and AAC
// in M4A or ADTS, in (Read) and out (WriteOpus, WriteAAC) with the platform's codecs
// (compressed.go). Format names a file by its first bytes, so that a refusal says what was
// sent.
package audiofile

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/braheezy/shine-mp3/pkg/mp3"
	gomp3 "github.com/hajimehoshi/go-mp3"
	"github.com/jfreymuth/oggvorbis"
	"github.com/mewkiz/flac"
	"github.com/mewkiz/flac/frame"
	"github.com/mewkiz/flac/meta"
	"github.com/shibukawa/hwnpu/internal/speechwire"
)

// The formats Format names.
const (
	WAV     = "wav"
	MP3     = "mp3"
	FLAC    = "flac"
	Vorbis  = "ogg"  // Ogg Vorbis
	Opus    = "opus" // Ogg Opus (Firefox's recordings)
	WebM    = "webm" // WebM or Matroska (Chrome's recordings, Opus)
	M4A     = "m4a"  // MP4 or M4A (AAC: Safari's recordings, an iPhone's voice memos)
	ADTS    = "aac"  // AAC in ADTS (.aac)
	Unknown = ""
)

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

// ErrFormat is Read's error for a format it does not read.
var ErrFormat = errors.New("audiofile: not a format read here (WAV, MP3, FLAC, Ogg Vorbis or Opus, WebM, M4A, AAC)")

// Read decodes an audio file of a format it reads (WAV, MP3, FLAC, Ogg Vorbis; Ogg Opus, WebM,
// M4A and ADTS with the platform's codecs, ErrNoCodec without) into mono samples in [-1, 1] at
// rate samples a second: its channels averaged, resampled.
func Read(data []byte, rate int) ([]float32, error) {
	var (
		pcm  []float32
		from int
		err  error
	)
	switch f := Format(data); f {
	case WAV:
		return speechwire.ReadWAVAt(data, rate)
	case MP3:
		pcm, from, err = readMP3(data)
	case FLAC:
		pcm, from, err = readFLAC(data)
	case Vorbis:
		pcm, from, err = readVorbis(data)
	case Opus, WebM, M4A, ADTS:
		return readCompressed(data, f, rate)
	default:
		return nil, ErrFormat
	}
	if err != nil {
		return nil, err
	}
	return speechwire.Resample(pcm, from, rate), nil
}

// mono averages interleaved channels.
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

// readMP3 decodes MP3 (go-mp3 gives 16 bit stereo).
func readMP3(data []byte) ([]float32, int, error) {
	d, err := gomp3.NewDecoder(bytes.NewReader(data))
	if err != nil {
		return nil, 0, fmt.Errorf("audiofile: mp3: %w", err)
	}
	raw, err := io.ReadAll(d)
	if err != nil {
		return nil, 0, fmt.Errorf("audiofile: mp3: %w", err)
	}
	x := make([]float32, len(raw)/2)
	for i := range x {
		x[i] = float32(int16(uint16(raw[2*i])|uint16(raw[2*i+1])<<8)) / 32768
	}
	return mono(x, 2), d.SampleRate(), nil
}

// readFLAC decodes FLAC.
func readFLAC(data []byte) ([]float32, int, error) {
	s, err := flac.New(bytes.NewReader(data))
	if err != nil {
		return nil, 0, fmt.Errorf("audiofile: flac: %w", err)
	}
	defer s.Close()
	scale := float32(math.Ldexp(1, int(s.Info.BitsPerSample)-1))
	var out []float32
	for {
		f, err := s.ParseNext()
		if err == io.EOF {
			break
		} else if err != nil {
			return nil, 0, fmt.Errorf("audiofile: flac: %w", err)
		}
		n := int(f.BlockSize)
		for i := range n {
			var v float32
			for _, sub := range f.Subframes {
				v += float32(sub.Samples[i])
			}
			out = append(out, v/float32(len(f.Subframes))/scale)
		}
	}
	return out, int(s.Info.SampleRate), nil
}

// readVorbis decodes Ogg Vorbis.
func readVorbis(data []byte) ([]float32, int, error) {
	x, f, err := oggvorbis.ReadAll(bytes.NewReader(data))
	if err != nil {
		return nil, 0, fmt.Errorf("audiofile: ogg vorbis: %w", err)
	}
	return mono(x, f.Channels), f.SampleRate, nil
}

// pcm16 are samples in [-1, 1] as 16 bit integers.
func pcm16(x []float32) []int16 {
	out := make([]int16, len(x))
	for i, v := range x {
		out[i] = int16(math.Round(float64(max(-1, min(1, v))) * 32767))
	}
	return out
}

// mp3Rates are the rates MP3 (MPEG 1, 2 and 2.5 layer III) takes.
var mp3Rates = []int{48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000}

// WriteMP3 writes mono samples in [-1, 1] as MP3 at 128 kbit/s, the same in both channels (the
// encoder's mono frames are not read back by go-mp3); a rate MP3 does not take is resampled to
// 24 kHz.
func WriteMP3(w io.Writer, x []float32, rate int) error {
	ok := false
	for _, r := range mp3Rates {
		ok = ok || r == rate
	}
	if !ok {
		x, rate = speechwire.Resample(x, rate, 24000), 24000
	}
	s := pcm16(x)
	both := make([]int16, 2*len(s))
	for i, v := range s {
		both[2*i], both[2*i+1] = v, v
	}
	return mp3.NewEncoder(rate, 2).Write(w, both)
}

// WriteFLAC writes mono samples in [-1, 1] as 16 bit FLAC.
func WriteFLAC(w io.Writer, x []float32, rate int) error {
	enc, err := flac.NewEncoder(w, &meta.StreamInfo{BlockSizeMin: 4096, BlockSizeMax: 4096, SampleRate: uint32(rate), NChannels: 1, BitsPerSample: 16, NSamples: uint64(len(x))})
	if err != nil {
		return err
	}
	s := pcm16(x)
	for i := 0; i < len(s); i += 4096 {
		block := s[i:min(len(s), i+4096)]
		samples := make([]int32, len(block))
		for j, v := range block {
			samples[j] = int32(v)
		}
		f := &frame.Frame{Header: frame.Header{HasFixedBlockSize: true, BlockSize: uint16(len(block)), SampleRate: uint32(rate),
			Channels: frame.ChannelsMono, BitsPerSample: 16},
			Subframes: []*frame.Subframe{{SubHeader: frame.SubHeader{Pred: frame.PredVerbatim}, NSamples: len(block), Samples: samples}}}
		if err := enc.WriteFrame(f); err != nil {
			return err
		}
	}
	return enc.Close()
}
