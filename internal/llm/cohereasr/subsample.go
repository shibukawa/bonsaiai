package cohereasr

import (
	"fmt"
	"runtime"
	"sync"

	vf32 "github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/sgemm"
)

// Subsampler is the encoder's downsampler (CohereAsrV2EncoderSubsamplingConv2D) on the CPU, without
// its output linear (pre_encode.out): the host's part of the graphs of tools/amd/iron_cohere_asr.py,
// whose encoder starts at that linear. A run only reads (the conversion's programs have their own,
// encoder.go's subsample), so model-recipes.yaml leaves this file out of the code the Core AI
// exports are made with.
//
// It runs over the clip's frames alone: each stride 2 stage's outputs are then all the clip's
// (transformers' masked length (L - 1) / 2 + 1 is the convolution's own over L frames with padding
// 1), so the stages' masks have nothing to zero, and its padding reads the zeros transformers'
// masks leave after the clip. The stages are held channels last, (time, mel, channel): the
// pointwise convolutions and the first one (as its im2col of nine taps) are sgemm's products, the
// depthwise ones nine taps a channel.
type Subsampler struct {
	ch, mels int
	conv0    []float32 // (ch, 9): the first convolution, from one channel
	bias0    []float32
	dw, dwb  [2][]float32 // the depthwise convolutions, (ch, 9) and (ch)
	pw, pwb  [2][]float32 // the pointwise ones, (out, in) and (out)
}

// TensorReader reads a tensor by its name in the checkpoint (llm.Weights does).
type TensorReader interface {
	Get(name string) ([]float32, []int, error)
}

// NewSubsampler reads the downsampler's weights of c from w (the checkpoint's names:
// encoder.pre_encode.conv.{0,2,3,5,6}).
func NewSubsampler(c *Config, w TensorReader) (*Subsampler, error) {
	ch, p := c.Enc.SubChannels, encPrefix+"pre_encode.conv."
	s := &Subsampler{ch: ch, mels: c.Enc.MelBins}
	get := func(name string, n int) ([]float32, error) {
		v, _, err := w.Get(p + name)
		if err != nil {
			return nil, err
		}
		if len(v) != n {
			return nil, fmt.Errorf("cohereasr: %s%s has %d values, not %d", p, name, len(v), n)
		}
		return v, nil
	}
	var err error
	if s.conv0, err = get("0.weight", ch*9); err != nil {
		return nil, err
	}
	if s.bias0, err = get("0.bias", ch); err != nil {
		return nil, err
	}
	for i, at := range []int{2, 5} {
		if s.dw[i], err = get(fmt.Sprintf("%d.weight", at), ch*9); err != nil {
			return nil, err
		}
		if s.dwb[i], err = get(fmt.Sprintf("%d.bias", at), ch); err != nil {
			return nil, err
		}
		if s.pw[i], err = get(fmt.Sprintf("%d.weight", at+1), ch*ch); err != nil {
			return nil, err
		}
		if s.pwb[i], err = get(fmt.Sprintf("%d.bias", at+1), ch); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// Width is a position's output: the channels times the mel bins left after the three stages
// (pre_encode.out's in-features).
func (s *Subsampler) Width() int { return s.ch * half(half(half(s.mels))) }

func half(n int) int { return (n + 1) / 2 }

// Run is the downsampler of the clip's log mel frames mel (frame major, frames x mel bins, as
// Features gives them; the clip's frames alone): Tokens(frames) positions of Width values, each
// position's channels major over the mel bins (as transformers flattens them before
// pre_encode.out).
func (s *Subsampler) Run(mel []float32, frames int) []float32 {
	ch := s.ch
	t, f := frames, s.mels
	// the first convolution: its im2col (each output's nine taps, zero past the edges), times the
	// kernel
	t1, f1 := half(t), half(f)
	cols := make([]float32, t1*f1*9)
	parallel(t1, func(i int) {
		for j := range f1 {
			row := cols[(i*f1+j)*9:]
			for kt := range 3 {
				ti := 2*i + kt - 1
				if ti < 0 || ti >= t {
					continue
				}
				for kf := range 3 {
					if fi := 2*j + kf - 1; fi >= 0 && fi < f {
						row[kt*3+kf] = mel[ti*f+fi]
					}
				}
			}
		}
	})
	h := biased(t1*f1, ch, s.bias0)
	sgemm.MulAdd(t1*f1, ch, 9, sgemm.A{Data: cols, Stride: 9}, sgemm.Transposed{Data: s.conv0, Stride: 9, N: ch}, h, ch, 0)
	vf32.SiLU(h, h)
	t, f = t1, f1
	for i := range 2 {
		d := s.depthwise(h, t, f, i)
		t, f = half(t), half(f)
		h = biased(t*f, ch, s.pwb[i])
		sgemm.MulAdd(t*f, ch, ch, sgemm.A{Data: d, Stride: ch}, sgemm.Transposed{Data: s.pw[i], Stride: ch, N: ch}, h, ch, 0)
		vf32.SiLU(h, h)
	}
	// (time, mel, channel) -> (time, channel x mel)
	out := make([]float32, t*ch*f)
	for i := range t {
		for j := range f {
			src := h[(i*f+j)*ch:]
			dst := out[i*ch*f:]
			for c := range ch {
				dst[c*f+j] = src[c]
			}
		}
	}
	return out
}

// depthwise is stage i's stride 2 depthwise 3x3 convolution of x (t, f, channels), padding 1.
func (s *Subsampler) depthwise(x []float32, t, f, i int) []float32 {
	ch := s.ch
	t2, f2 := half(t), half(f)
	// the taps tap-major, so that each is a row over the channels
	var taps [9][]float32
	for k := range 9 {
		taps[k] = make([]float32, ch)
		for c := range ch {
			taps[k][c] = s.dw[i][c*9+k]
		}
	}
	y := biased(t2*f2, ch, s.dwb[i])
	parallel(t2, func(a int) {
		for b := range f2 {
			dst := y[(a*f2+b)*ch : (a*f2+b+1)*ch]
			for kt := range 3 {
				ti := 2*a + kt - 1
				if ti < 0 || ti >= t {
					continue
				}
				for kf := range 3 {
					fi := 2*b + kf - 1
					if fi < 0 || fi >= f {
						continue
					}
					src, w := x[(ti*f+fi)*ch:(ti*f+fi+1)*ch], taps[kt*3+kf]
					for c := range dst {
						dst[c] += w[c] * src[c]
					}
				}
			}
		}
	})
	return y
}

// biased is rows rows of bias.
func biased(rows, ch int, bias []float32) []float32 {
	out := make([]float32, rows*ch)
	for r := range rows {
		copy(out[r*ch:(r+1)*ch], bias)
	}
	return out
}

// parallel runs fn(0..n-1) over the CPUs.
func parallel(n int, fn func(int)) {
	workers := min(runtime.GOMAXPROCS(0), n)
	var wg sync.WaitGroup
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := w; i < n; i += workers {
				fn(i)
			}
		}()
	}
	wg.Wait()
}
