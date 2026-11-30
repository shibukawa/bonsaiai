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

	"github.com/shibukawa/hwmediacodec/audiocodec"
	"github.com/shibukawa/hwmediacodec/mediaformat"
	"github.com/shibukawa/hwmediacodec/mediaformat/adts"
	"github.com/shibukawa/hwmediacodec/mediaformat/mp4"
	"github.com/shibukawa/hwmediacodec/mediaformat/ogg"
	"github.com/shibukawa/hwmediacodec/mediaformat/webm"
	"github.com/shibukawa/hwnpu/internal/speechwire"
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

// readCompressed decodes a compressed file into mono at rate: the encoder's delay at its start
// is dropped.
func readCompressed(data []byte, f string, rate int) ([]float32, error) {
	src, format, err := source(data, f)
	if err != nil {
		return nil, err
	}
	ctx := context.Background()
	dec, err := audiocodec.NewDecoder(ctx, audiocodec.Format(format), audiocodec.WithSampleFormat(audiocodec.F32))
	if err != nil {
		return nil, noCodec(format.Codec, err)
	}
	defer dec.Close()
	var out []float32
	from, channels := format.SampleRate, max(format.Channels, 1)
	drain := func() error {
		for {
			fr, err := dec.Receive(ctx)
			if errors.Is(err, audiocodec.ErrAgain) || err == io.EOF {
				return nil
			} else if err != nil {
				return err
			}
			from, channels = fr.SampleRate, fr.Channels
			out = append(out, fr.Float32s()...)
		}
	}
	for {
		p, err := src.ReadPacket()
		if err == io.EOF {
			break
		} else if err != nil {
			return nil, fmt.Errorf("audiofile: %s: %w", f, err)
		}
		for {
			err := dec.Send(ctx, audiocodec.Packet(p))
			if !errors.Is(err, audiocodec.ErrAgain) {
				if err != nil {
					return nil, fmt.Errorf("audiofile: %s: %w", f, err)
				}
				break
			}
			if err := drain(); err != nil {
				return nil, err
			}
		}
		if err := drain(); err != nil {
			return nil, err
		}
	}
	if err := dec.Flush(ctx); err != nil {
		return nil, fmt.Errorf("audiofile: %s: %w", f, err)
	}
	if err := drain(); err != nil {
		return nil, err
	}
	if skip := format.Delay * channels; skip > 0 && skip < len(out) {
		out = out[skip:]
	}
	return speechwire.Resample(mono(out, channels), from, rate), nil
}

// encode encodes mono samples at rate with the codec c, the first of rates it takes (the
// samples resampled to it), and hands the stream's format and its packets to write.
func encode(c audiocodec.Codec, x []float32, rate int, rates []int, write func(mediaformat.AudioFormat, []audiocodec.Packet) error) error {
	ctx := context.Background()
	var (
		enc audiocodec.Encoder
		err error
	)
	for _, r := range rates {
		if enc, err = audiocodec.NewEncoder(ctx, c, r, 1, audiocodec.WithSampleFormat(audiocodec.F32)); err == nil {
			x = speechwire.Resample(x, rate, r)
			rate = r
			break
		}
		if !errors.Is(err, audiocodec.ErrUnsupported) {
			return err
		}
	}
	if enc == nil {
		return noCodec(c, err)
	}
	defer enc.Close()
	var packets []audiocodec.Packet
	drain := func() error {
		for {
			p, err := enc.Receive(ctx)
			if errors.Is(err, audiocodec.ErrAgain) || err == io.EOF {
				return nil
			} else if err != nil {
				return err
			}
			packets = append(packets, p)
		}
	}
	for {
		err := enc.Send(ctx, audiocodec.F32Frame(x, rate, 1, 0))
		if !errors.Is(err, audiocodec.ErrAgain) {
			if err != nil {
				return err
			}
			break
		}
		if err := drain(); err != nil {
			return err
		}
	}
	if err := enc.Flush(ctx); err != nil {
		return err
	}
	if err := drain(); err != nil {
		return err
	}
	return write(mediaformat.AudioFormat(enc.Format()), packets)
}

// WriteOpus writes mono samples in [-1, 1] as Ogg Opus (OpenAI's "opus"), at 48 kHz (24 kHz
// where the codec takes no other).
func WriteOpus(w io.Writer, x []float32, rate int) error {
	return encode(audiocodec.Opus, x, rate, []int{48000, 24000}, func(f mediaformat.AudioFormat, ps []audiocodec.Packet) error {
		ow, err := ogg.NewWriter(w, f, uint32(f.SampleRate))
		if err != nil {
			return err
		}
		for _, p := range ps {
			if err := ow.WritePacket(mediaformat.Packet(p)); err != nil {
				return err
			}
		}
		return ow.Close()
	})
}

// WriteAAC writes mono samples in [-1, 1] as AAC in ADTS (OpenAI's "aac"), at the rate given
// when the codec takes it, else 48 or 44.1 kHz.
func WriteAAC(w io.Writer, x []float32, rate int) error {
	return encode(audiocodec.AAC, x, rate, []int{rate, 48000, 44100}, func(f mediaformat.AudioFormat, ps []audiocodec.Packet) error {
		aw, err := adts.NewWriter(w, f)
		if err != nil {
			return err
		}
		for _, p := range ps {
			if err := aw.WritePacket(mediaformat.Packet(p)); err != nil {
				return err
			}
		}
		return nil
	})
}

// CanWrite reports whether this machine has the codec to write the format (Opus or ADTS; the
// others are written in Go): nil, else an error that matches ErrNoCodec.
func CanWrite(f string) error {
	c, rates := audiocodec.Opus, []int{48000, 24000}
	switch f {
	case Opus:
	case ADTS:
		c, rates = audiocodec.AAC, []int{48000, 44100}
	default:
		return nil
	}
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
