package speech

import (
	"context"
	"fmt"
	"io"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3gen"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// Voice is the speech output of LFM3-Audio or LFM3-Omni without its text model: the depth decoder,
// the codec decoder and the host's tables of an export of tools/amd/iron_lfm3speech.py
// (LFM3-Audio-2B-TTS's, LFM3-Omni-2B-TTS's). A chat model of the same checkpoint whose export
// writes its final hidden state (iron_lfm3 --speech-hidden) speaks with it: each frame's codes from
// that h (Frame), the frame fed back to it as one row (Feedback), the frames turned into samples
// (Decoder). It is Synth's own, run by another text model.
type Voice struct {
	s *Synth
}

// OpenVoice opens the speech output of the export dir (IronConfig's depth, codec and tables).
func OpenVoice(ctx context.Context, dir string, log io.Writer) (*Voice, error) {
	c := IronConfig(dir)
	_, tm, err := llm.LoadConfig(filepath.Join(dir, "config.json"), lfm3.Arch.Name)
	if err != nil {
		return nil, err
	}
	_, dm, err := llm.LoadConfig(filepath.Join(dir, "config.json"), lfm3gen.DepthArch.Name)
	if err != nil {
		return nil, err
	}
	_, cm, err := llm.LoadConfig(filepath.Join(dir, "audio_tokenizer", "config.json"), lfm3gen.CodecArch.Name)
	if err != nil {
		return nil, err
	}
	t0 := time.Now()
	s := &Synth{text: tm.(*lfm3.Config), depth: dm.(*lfm3gen.Depth), codec: cm.(*lfm3gen.Codec), rows: map[string][]float32{}}
	s.Sampling = Sampling{s.depth.Temperature, s.depth.TopK, s.depth.Repetition, s.depth.RepWindow}
	if err := s.Sampling.override(filepath.Join(dir, "generation_config.json")); err != nil {
		return nil, err
	}
	if s.w, err = llm.OpenWeights(c.Weights, lfm3.Arch); err != nil {
		return nil, err
	}
	s.closers = append(s.closers, s.w)
	open := func(path string) (runner.Program, error) {
		if !iron.IsGraph(path) {
			return runner.Open(ctx, nil, path) // a Core ML package on the CPU interpreter (DepthCPU)
		}
		if s.dev == nil {
			if s.dev, err = bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD)); err != nil {
				return nil, err
			}
		}
		return iron.OpenGraphProgram(ctx, s.dev, path)
	}
	if s.dprog, err = open(c.Depth); err != nil {
		s.Close()
		return nil, err
	}
	s.closers = append(s.closers, s.dprog)
	if s.cprog, err = open(c.Codec); err != nil {
		s.Close()
		return nil, err
	}
	s.closers = append(s.closers, s.cprog)
	if err := s.check(); err != nil {
		s.Close()
		return nil, err
	}
	if log != nil {
		fmt.Fprintf(log, "speech: depth decoder and codec decoder (%d frames per call) of %s loaded in %.1fs\n", s.cfr, filepath.Base(dir), time.Since(t0).Seconds())
	}
	return &Voice{s: s}, nil
}

// Close releases the programs.
func (v *Voice) Close() error { return v.s.Close() }

// Rate is the samples a second of the speech (24 kHz).
func (v *Voice) Rate() int { return v.s.codec.SampleRate }

// Hidden is the width of the hidden state Frame reads (the text model's).
func (v *Voice) Hidden() int { return v.s.depth.TextHidden }

// Omni reports whether the voice is LFM3-Omni's (its sampling's defaults).
func (v *Voice) Omni() bool { return v.s.depth.Omni }

// Frame samples one frame's codes from the text model's hidden state h, hist the frames before
// it (the repetition penalty's); eos when the depth decoder ended the speech (a frame with the end
// of audio code), which is not spoken.
func (v *Voice) Frame(ctx context.Context, h []float32, hist [][]int32, rng *rand.Rand) (codes []int32, eos bool, err error) {
	codes, err = v.s.frame(ctx, h, hist, rng)
	if err != nil {
		return nil, false, err
	}
	return codes, slices.Contains(codes, v.eos()), nil
}

func (v *Voice) eos() int32 { return int32(v.s.depth.Vocab - 1) }

// EOSFrame is the frame the text model reads after the end of the speech: every codebook's end
// of audio code (the reference's).
func (v *Voice) EOSFrame() []int32 {
	return slices.Repeat([]int32{v.eos()}, v.s.depth.Codebooks)
}

// Feedback is the text model's next input after a frame: the sum of its codes' rows of the
// feedback table, a row of the text model's width.
func (v *Voice) Feedback(codes []int32) ([]float32, error) { return v.s.feedback(codes) }

// Decoder decodes frames as they come: each call of Add gives the samples of the frames added
// since the last, decoded with the look back of the codec before them (the codec is causal, so
// they are the samples of the whole decoded at once); Flush gives the rest.
func (v *Voice) Decoder() *StreamDecoder {
	return &StreamDecoder{v: v, istft: NewISTFT(v.s.codec.NFFT, v.s.codec.Hop)}
}

// StreamDecoder is Voice.Decoder's.
type StreamDecoder struct {
	v      *Voice
	frames [][]int32
	done   int // frames whose samples are given
	istft  *ISTFT
}

// Add takes frames and returns the samples of every frame not decoded yet.
func (d *StreamDecoder) Add(ctx context.Context, frames ...[]int32) ([]float32, error) {
	d.frames = append(d.frames, frames...)
	if d.done == len(d.frames) {
		return nil, nil
	}
	c := d.v.s.codec
	overlap := (c.Lookback() + c.FrameStack - 1) / c.FrameStack
	start := max(0, d.done-overlap)
	stft, err := DecodeCodec(ctx, c, d.v.s.cprog, d.v.s.cfr, d.frames[start:])
	if err != nil {
		return nil, err
	}
	w := 2 * c.Bins() * c.FrameStack // values a frame
	stft = stft[(d.done-start)*w:]
	d.done = len(d.frames)
	return d.istft.Frames(stft), nil
}

// Flush gives the samples the inverse STFT holds back.
func (d *StreamDecoder) Flush() []float32 { return d.istft.Flush() }
