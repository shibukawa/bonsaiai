package iron

import (
	"fmt"
	"path/filepath"
	"strconv"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// The next layer's experts guessed in a decode step routed on the device (ExpertsPool.Guess:
// Qwen3.6 and Qwen4 with places): when the host gives layer l's choices their places (route),
// it reads layer l's normed input, runs layer l+1's router on it on the CPU, and copies the
// guesses not in a place into layer l+1's places while the device runs layer l's experts and
// layer l+1's attention (prefetch). Layer l+1's router sees its own input, which differs from
// layer l's by one layer's update: of its 8 choices the top 16 guesses hold about 3 in 4.

type nextGuess struct {
	man  *ExpertsGuess
	wt   [][]float32 // by layer: (Hidden, Experts)
	x    []float32
	vals []float32
	n    int // guesses a layer (BONSAIAI_DEV=iron.guess=N, 0 none)
	// done is closed when the guess running in the background (its router on the CPU, then
	// prefetch) has ended; nil for none. Whatever reads or changes the places waits (wait).
	done chan struct{}
}

// waitGuess waits for the guess running in the background, if any.
func (m *Model) waitGuess() {
	if g := m.guess; g != nil && g.done != nil {
		<-g.done
		g.done = nil
	}
}

// guessDefault is the guesses a layer.
const guessDefault = 8

func (m *Model) openGuess() error {
	if m.pool == nil || m.pool.man.Guess == nil || m.pool.man.SharedPlaces || m.router != nil {
		return nil
	}
	eg := m.pool.man.Guess
	n := guessDefault
	if v, ok := devenv.Get("iron.guess"); ok {
		if k, err := strconv.Atoi(v); err == nil && k >= 0 {
			n = k
		}
	}
	if n == 0 {
		return nil
	}
	E, K := eg.Experts, eg.Hidden
	if E != m.pool.E || len(eg.Layers) > m.pool.L {
		return fmt.Errorf("iron: experts_guess of %d experts, %d layers for a pool of %d, %d", E, len(eg.Layers), m.pool.E, m.pool.L)
	}
	all, err := readFloat32s(filepath.Join(m.dir, eg.File))
	if err != nil {
		return fmt.Errorf("iron: experts_guess: %w", err)
	}
	g := &nextGuess{man: eg, x: make([]float32, K), vals: make([]float32, E), n: n}
	for l, lay := range eg.Layers {
		w := int64(K * E)
		if lay.Offset%4 != 0 || lay.Offset/4+w > int64(len(all)) {
			return fmt.Errorf("iron: experts_guess: layer %d past %s", l, eg.File)
		}
		if _, ok := m.decode.m.Buffers[lay.X]; !ok {
			return fmt.Errorf("iron: experts_guess: the decode step has no buffer %s", lay.X)
		}
		g.wt = append(g.wt, all[lay.Offset/4:lay.Offset/4+w:lay.Offset/4+w])
	}
	m.guess = g
	return nil
}

// guessFrom guesses layer l+1's experts from layer l's normed input and copies them in (prefetch),
// in the background while the device runs layer l's experts: the router reads 2 MiB a layer.
func (m *Model) guessFrom(l int) error {
	g := m.guess
	if g == nil || l+1 >= len(g.man.Layers) || l+1 >= m.pool.L || m.pool.places[l+1].at == nil {
		return nil
	}
	m.waitGuess()
	E, K := g.man.Experts, g.man.Hidden
	x, err := m.viewRegion(m.decode, regionOf(m.decode, g.man.Layers[l].X), 2*K)
	if err != nil {
		return err
	}
	vecops.BF16ToF32(g.x, x)
	done := make(chan struct{})
	g.done = done
	go func() {
		defer close(done)
		clear(g.vals)
		wt := g.wt[l+1]
		for k, a := range g.x {
			if a != 0 {
				f32.Axpy(g.vals, a, wt[k*E:(k+1)*E])
			}
		}
		m.prefetch(l+1, g.vals, g.n)
	}()
	return nil
}
