package cohereasr

import (
	"math"
	"runtime"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/llm/lfm3audio"
)

// The feature extractor of Cohere Transcribe (transformers' CohereAsrFeatureExtractor, NeMo's
// featurizer).
const (
	// SampleRate is the rate the encoder hears.
	SampleRate = 16000
	nFFT       = 512
	winLength  = 400
	hop        = 160
	preemph    = 0.97
	logGuard   = 1.0 / (1 << 24) // 2^-24
	normEps    = 1e-5
)

// Features returns the log mel frames of a clip (samples at SampleRate, in [-1, 1]), mels wide,
// time major, as CohereAsrFeatureExtractor computes them for one clip with its dither off (it
// adds seeded Gaussian noise of 1e-5): 1 + len/hop frames, of which the first valid = len/hop are
// the clip's and the rest zero. The samples are pre-emphasized (x[i] - 0.97 x[i-1]), padded by
// n_fft/2 zeros on each side (a centered STFT), framed every 160 samples under a 400 sample
// symmetric Hann window centered in 512, their power spectrum taken through the Slaney mel
// filters (0 to 8 kHz, area normalized), the natural log with a guard of 2^-24 added, and each
// mel bin normalized over the clip's frames: less its mean, over its standard deviation (of n-1)
// plus 1e-5.
func Features(samples []float32, mels int) (feats []float32, valid int) {
	n := len(samples)
	x := make([]float64, n+nFFT)
	for i, v := range samples {
		s := float64(v)
		if i > 0 {
			s -= preemph * float64(samples[i-1])
		}
		x[nFFT/2+i] = s
	}
	frames := 1 + n/hop
	valid = n / hop
	window := make([]float64, nFFT)
	off := (nFFT - winLength) / 2
	for i := 0; i < winLength; i++ {
		window[off+i] = 0.5 * (1 - math.Cos(2*math.Pi*float64(i)/(winLength-1)))
	}
	filters := lfm3audio.MelFilters(mels, nFFT, SampleRate)
	bins := nFFT/2 + 1
	cos, sin := make([]float64, nFFT), make([]float64, nFFT)
	for i := range cos {
		a := 2 * math.Pi * float64(i) / nFFT
		cos[i], sin[i] = math.Cos(a), math.Sin(a)
	}
	logs := make([]float64, frames*mels)
	var wg sync.WaitGroup
	workers := runtime.GOMAXPROCS(0)
	for wk := 0; wk < workers; wk++ {
		wg.Add(1)
		go func(wk int) {
			defer wg.Done()
			in := make([]float64, nFFT)
			power := make([]float64, bins)
			for f := wk; f < valid; f += workers {
				for j := range in {
					in[j] = window[j] * x[f*hop+j]
				}
				lfm3audio.PowerSpectrum(power, in, cos, sin)
				for m := 0; m < mels; m++ {
					var s float64
					for k, p := range power {
						s += filters[m*bins+k] * p
					}
					logs[f*mels+m] = math.Log(s + logGuard)
				}
			}
		}(wk)
	}
	wg.Wait()
	feats = make([]float32, frames*mels)
	if valid == 0 {
		return feats, 0
	}
	for m := 0; m < mels; m++ {
		var mean float64
		for f := 0; f < valid; f++ {
			mean += logs[f*mels+m]
		}
		mean /= float64(valid)
		var v float64
		for f := 0; f < valid; f++ {
			d := logs[f*mels+m] - mean
			v += d * d
		}
		// transformers divides by n - 1: a clip of one frame gives a NaN there, 0 here
		std := 0.0
		if valid > 1 {
			std = math.Sqrt(v / float64(valid-1))
		}
		for f := 0; f < valid; f++ {
			feats[f*mels+m] = float32((logs[f*mels+m] - mean) / (std + normEps))
		}
	}
	return feats, valid
}
