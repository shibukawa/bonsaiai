package audiofile

// The compressed formats of the browsers and phones: Opus in WebM (Chrome's recordings) and in
// Ogg (Firefox's, and OpenAI's "opus"), AAC in MP4/M4A (Safari's, an iPhone's voice memos) and
// in ADTS (.aac, OpenAI's "aac"). The containers are split and assembled in Go
// (github.com/shibukawa/hwmediacodec/mediaformat); the codecs are the platform's own, loaded at
// run time (github.com/shibukawa/hwmediacodec/audiocodec: AudioToolbox on macOS, Media
// Foundation on Windows, libopus, libavcodec or libfdk-aac on Linux). A machine without them
// reads and writes the others still, and says what it lacks.

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/shibukawa/bonsaiai/internal/speechwire"
	"github.com/shibukawa/hwmediacodec/audiocodec"
	"github.com/shibukawa/hwmediacodec/mediaformat"
	"github.com/shibukawa/hwmediacodec/mediaformat/adts"
	"github.com/shibukawa/hwmediacodec/mediaformat/mp4"
	"github.com/shibukawa/hwmediacodec/mediaformat/ogg"
	"github.com/shibukawa/hwmediacodec/mediaformat/webm"
)

// ErrNoCodec is the error of a format whose codec this machine does not have.
var ErrNoCodec = errors.New("audiofile: no codec of this machine for it")

// noCodec explains err when it says the platform has no codec for c.
func noCodec(c string, err error) error {
	if errors.Is(err, audiocodec.ErrUnsupported) {
		return fmt.Errorf("%w: %s needs the system's codec (Linux: libopus for Opus, libavcodec or libfdk-aac for AAC): %v", ErrNoCodec, c, err)
	}
	return err
}

// source is the audio track of a compressed file and its format.
func source(data []byte, f string) (mediaformat.PacketReader, mediaformat.AudioFormat, error) {
	r := bytes.NewReader(data)
	switch f {
	case WebM:
		d, err := webm.NewDemuxer(r)
		if err != nil {
			return nil, mediaformat.AudioFormat{}, fmt.Errorf("audiofile: webm: %w", err)
		}
		a := d.Audio()
		if a == nil {
			return nil, mediaformat.AudioFormat{}, fmt.Errorf("audiofile: webm: no Opus track")
		}
		return a.PacketSource(), a.Format(), nil
	case M4A:
		d, err := mp4.NewDemuxer(r)
		if err != nil {
			return nil, mediaformat.AudioFormat{}, fmt.Errorf("audiofile: mp4: %w", err)
		}
		a := d.Audio()
		if a == nil {
			return nil, mediaformat.AudioFormat{}, fmt.Errorf("audiofile: mp4: no AAC or Opus track")
		}
		return a.PacketSource(), a.Format(), nil
	case Opus:
		o, err := ogg.NewReader(r)
		if err != nil {
			return nil, mediaformat.AudioFormat{}, fmt.Errorf("audiofile: ogg: %w", err)
		}
		return o, o.Format(), nil
	case ADTS:
		a, err := adts.NewReader(r)
		if err != nil {
			return nil, mediaformat.AudioFormat{}, fmt.Errorf("audiofile: adts: %w", err)
		}
		return a, a.Format(), nil
	}
	return nil, mediaformat.AudioFormat{}, fmt.Errorf("%w: %s", ErrFormat, f)
}

// readCompressed decodes a compressed file: the encoder's delay at its start is dropped.
func readCompressed(data []byte, f string) (Audio, error) {
	src, format, err := source(data, f)
	if err != nil {
		return Audio{}, err
	}
	ctx := context.Background()
	dec, err := audiocodec.NewDecoder(ctx, audiocodec.Format(format), audiocodec.WithSampleFormat(audiocodec.F32))
	if err != nil {
		return Audio{}, noCodec(format.Codec, err)
	}
	defer dec.Close()
	a := Audio{Rate: format.SampleRate, Channels: max(format.Channels, 1)}
	drain := func() error {
		for {
			fr, err := dec.Receive(ctx)
			if errors.Is(err, audiocodec.ErrAgain) || err == io.EOF {
				return nil
			} else if err != nil {
				return err
			}
			a.Rate, a.Channels = fr.SampleRate, fr.Channels
			a.Samples = append(a.Samples, fr.Float32s()...)
		}
	}
	for {
		p, err := src.ReadPacket()
		if err == io.EOF {
			break
		} else if err != nil {
			return Audio{}, fmt.Errorf("audiofile: %s: %w", f, err)
		}
		for {
			err := dec.Send(ctx, audiocodec.Packet(p))
			if !errors.Is(err, audiocodec.ErrAgain) {
				if err != nil {
					return Audio{}, fmt.Errorf("audiofile: %s: %w", f, err)
				}
				break
			}
			if err := drain(); err != nil {
				return Audio{}, err
			}
		}
		if err := drain(); err != nil {
			return Audio{}, err
		}
	}
	if err := dec.Flush(ctx); err != nil {
		return Audio{}, fmt.Errorf("audiofile: %s: %w", f, err)
	}
	if err := drain(); err != nil {
		return Audio{}, err
	}
	if skip := format.Delay * a.Channels; skip > 0 && skip < len(a.Samples) {
		a.Samples = a.Samples[skip:]
	}
	return a, nil
}

// codecOf is the codec of a compressed format, and the rates to try for it.
func codecOf(f string, rate int) (audiocodec.Codec, []int) {
	if f == Opus || f == WebM {
		return audiocodec.Opus, []int{48000, 24000}
	}
	return audiocodec.AAC, []int{rate, 48000, 44100}
}

// encode encodes a clip with the codec c at the first of rates it takes (up to 2 channels; the
// samples resampled to it), and returns the stream's format and its packets.
func encode(c audiocodec.Codec, a Audio, rates []int) (mediaformat.AudioFormat, []mediaformat.Packet, error) {
	if a.Channels > 2 {
		a = Audio{Samples: stereo(a), Rate: a.Rate, Channels: 2}
	}
	ctx := context.Background()
	var (
		enc audiocodec.Encoder
		err error
	)
	for _, r := range rates {
		if enc, err = audiocodec.NewEncoder(ctx, c, r, a.Channels, audiocodec.WithSampleFormat(audiocodec.F32)); err == nil {
			if r != a.Rate {
				chs := Channels(a)
				for i := range chs {
					chs[i] = speechwire.Resample(chs[i], a.Rate, r)
				}
				a = Audio{Samples: interleave(chs), Rate: r, Channels: a.Channels}
			}
			break
		}
		if !errors.Is(err, audiocodec.ErrUnsupported) {
			return mediaformat.AudioFormat{}, nil, err
		}
	}
	if enc == nil {
		return mediaformat.AudioFormat{}, nil, noCodec(c, err)
	}
	defer enc.Close()
	var packets []mediaformat.Packet
	drain := func() error {
		for {
			p, err := enc.Receive(ctx)
			if errors.Is(err, audiocodec.ErrAgain) || err == io.EOF {
				return nil
			} else if err != nil {
				return err
			}
			packets = append(packets, mediaformat.Packet(p))
		}
	}
	for {
		err := enc.Send(ctx, audiocodec.F32Frame(a.Samples, a.Rate, a.Channels, 0))
		if !errors.Is(err, audiocodec.ErrAgain) {
			if err != nil {
				return mediaformat.AudioFormat{}, nil, err
			}
			break
		}
		if err := drain(); err != nil {
			return mediaformat.AudioFormat{}, nil, err
		}
	}
	if err := enc.Flush(ctx); err != nil {
		return mediaformat.AudioFormat{}, nil, err
	}
	if err := drain(); err != nil {
		return mediaformat.AudioFormat{}, nil, err
	}
	return mediaformat.AudioFormat(enc.Format()), packets, nil
}

// writeCompressed encodes a clip and puts it in its container: Opus in Ogg or WebM, AAC in ADTS
// or M4A (WebM and M4A want w to seek).
func writeCompressed(w io.Writer, f string, a Audio) error {
	c, rates := codecOf(f, a.Rate)
	format, packets, err := encode(c, a, rates)
	if err != nil {
		return err
	}
	var pw mediaformat.PacketWriter
	closer := func() error { return nil }
	switch f {
	case Opus:
		ow, err := ogg.NewWriter(w, format, uint32(format.SampleRate))
		if err != nil {
			return err
		}
		pw, closer = ow, ow.Close
	case ADTS:
		aw, err := adts.NewWriter(w, format)
		if err != nil {
			return err
		}
		pw = aw
	case M4A, WebM:
		ws, ok := w.(io.WriteSeeker)
		if !ok {
			return fmt.Errorf("audiofile: %s is written to a file (it seeks)", f)
		}
		if f == M4A {
			m, err := mp4.NewMuxer(ws)
			if err != nil {
				return err
			}
			aw, err := m.AddAudioTrack(format, uint32(format.SampleRate))
			if err != nil {
				return err
			}
			pw, closer = aw, m.Close
		} else {
			m, err := webm.NewMuxer(ws)
			if err != nil {
				return err
			}
			aw, err := m.AddAudioTrack(format, uint32(format.SampleRate))
			if err != nil {
				return err
			}
			pw, closer = aw, m.Close
		}
	}
	for _, p := range packets {
		if err := pw.WritePacket(p); err != nil {
			return err
		}
	}
	return closer()
}

// WriteOpus writes mono samples in [-1, 1] as Ogg Opus (OpenAI's "opus", Write).
func WriteOpus(w io.Writer, x []float32, rate int) error {
	return Write(w, Opus, Audio{Samples: x, Rate: rate, Channels: 1})
}

// WriteAAC writes mono samples in [-1, 1] as AAC in ADTS (OpenAI's "aac", Write).
func WriteAAC(w io.Writer, x []float32, rate int) error {
	return Write(w, ADTS, Audio{Samples: x, Rate: rate, Channels: 1})
}

// CanWrite reports whether this machine has the codec to write the format (Opus, ADTS, M4A,
// WebM; the others are written in Go): nil, else an error that matches ErrNoCodec.
func CanWrite(f string) error {
	switch f {
	case Opus, ADTS, M4A, WebM:
	default:
		return nil
	}
	c, rates := codecOf(f, 48000)
	var err error
	for _, r := range rates {
		var enc audiocodec.Encoder
		if enc, err = audiocodec.NewEncoder(context.Background(), c, r, 1); err == nil {
			enc.Close()
			return nil
		}
	}
	return noCodec(c, err)
}
