package runner

import (
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/shibukawa/bonsaiai"
)

// StageBudget is how much of one stage's outputs Stages lets the host hold: the float32 values of
// every picture that goes through the stage together. A VAE's last stages give 0.5 to 1.2 GB a
// picture at 1024 x 1024 (128 to 288 channels); past about this much, pictures decoded together
// take as long as one after another, or longer (Sana's two together 2.4 s of 2.7, Qwen-Image's two
// 7.3 s for 6.5; docs/design/image-models.md).
const StageBudget = 1280 << 20

// StageRun runs stage i's program p on one picture's input x.
type StageRun func(i int, p Program, x []float32) ([]float32, error)

// Stages runs the programs names (a VAE's stages), each on the output of the one before, over
// the inputs xs, one of each picture: the last stage's outputs. A stage is loaded once and runs
// every picture before the next stage loads (with ahead the next one loads meanwhile, as InTurn),
// so that only its first run follows a load: a stage's first call is its slow one. Where a
// stage's outputs for all the pictures would pass budget (StageBudget), as many pictures as fit
// go on to the end, and the others then start again from that stage: the narrow stages run every
// picture together, the wide ones as many as the host holds.
//
// told, when not nil, is told each time pictures are through a stage, in d: i is the last of the
// total (len(xs) x len(names)) stages of pictures done so far, so that one picture is told of its
// stage i of total as that ends.
func Stages(ctx context.Context, names []string, ahead bool, open OpenFunc, xs [][]float32, budget int, run StageRun,
	told func(i, total int, d time.Duration)) ([][]float32, error) {
	s := &stages{ctx: ctx, names: names, ring: NewRing(names, ahead, open), budget: budget, run: run, told: told, total: len(xs) * len(names)}
	defer s.ring.Close()
	return s.from(0, xs)
}

type stages struct {
	ctx         context.Context
	names       []string
	ring        *Ring
	budget      int
	run         StageRun
	told        func(i, total int, d time.Duration)
	done, total int
}

// from runs the stages first.. on xs.
func (s *stages) from(first int, xs [][]float32) ([][]float32, error) {
	for i := first; i < len(s.names) && len(xs) > 0; i++ {
		t0 := time.Now()
		p, err := s.ring.take(s.ctx, i, i+1 < len(s.names))
		if err != nil {
			return nil, err
		}
		n := len(xs) // the pictures this stage runs together
		ys := make([][]float32, 0, n)
		for k := 0; k < n; k++ {
			y, err := s.run(i, p, xs[k])
			if err != nil {
				p.Close()
				return nil, fmt.Errorf("%s: %w", s.names[i], err)
			}
			ys = append(ys, y)
			if b := 4 * len(y); k == 0 && n*b > s.budget {
				n = max(1, s.budget/b)
			}
		}
		p.Close()
		s.done += n
		if s.told != nil {
			s.told(s.done-1, s.total, time.Since(t0))
		}
		if n < len(xs) {
			head, err := s.from(i+1, ys)
			if err != nil {
				return nil, err
			}
			tail, err := s.from(i, xs[n:])
			if err != nil {
				return nil, err
			}
			return append(head, tail...), nil
		}
		xs = ys
	}
	return xs, nil
}

// f16Program is a program whose input and output buffers hold fp16 values (the device's):
// Chain hands one's output to the next one's input as it is.
type f16Program interface {
	Program
	// f16In is input name's buffer, f16Out the output's (its values until the next run).
	f16In(name string) []byte
	f16Out() []byte
	// runF16 runs on what the input buffers hold.
	runF16(ctx context.Context) error
}

func (p *devProgram) f16In(name string) []byte { return p.p.In[name] }
func (p *devProgram) f16Out() []byte           { return p.p.Out["y"] }
func (p *devProgram) runF16(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return p.p.Run()
}

// Chain runs the programs names (a VAE's stages, each with the one input x) in turn on one
// picture's x, each on the output of the one before: Stages of one picture, but a stage's output
// goes into the next stage's input buffer as fp16, and the host holds no float32 copy of the
// values between stages (a VAE's wide stages give 0.5 to 1.2 GB each at 1024 x 1024 in float32,
// held twice in Stages: a stage's input and its output). A stage is closed once its output is
// handed on; with ahead the next one then loads while this one runs, so that two are held at a
// time, as in Stages (without ahead one, a stage's output copied before it closes). Programs
// without fp16 buffers (the CPU interpreter's) take float32.
func Chain(ctx context.Context, names []string, ahead bool, open OpenFunc, x []float32) ([]float32, error) {
	r := NewRing(names, ahead, open)
	defer r.Close()
	var prev f16Program // the stage that ran, its output not handed on yet
	defer func() {
		if prev != nil {
			prev.Close()
		}
	}()
	var held []byte // without ahead: prev's output, prev closed before the next one loads
	for i, name := range names {
		if !ahead && prev != nil {
			held = slices.Clone(prev.f16Out())
			prev.Close()
			prev = nil
		}
		p, err := r.get(ctx, i)
		if err != nil {
			return nil, err
		}
		out := held
		if prev != nil {
			out = prev.f16Out()
		}
		fp, f16 := p.(f16Program)
		switch {
		case out != nil && f16:
			in := fp.f16In("x")
			if len(in) != len(out) {
				p.Close()
				return nil, fmt.Errorf("%s: input x of %d bytes after %s's output of %d", name, len(in), names[i-1], len(out))
			}
			copy(in, out)
		case out != nil:
			x = make([]float32, len(out)/2)
			bonsaiai.DecodeF16(x, out)
		}
		held = nil
		if prev != nil {
			prev.Close()
			prev = nil
		}
		if i+1 < len(names) {
			r.loadAhead(ctx, i+1)
		}
		if !f16 {
			x, err = p.Run(ctx, map[string][]float32{"x": x})
			p.Close()
			if err != nil {
				return nil, fmt.Errorf("%s: %w", name, err)
			}
			continue
		}
		if x != nil { // the first stage, or one after a float32 program
			in := fp.f16In("x")
			if len(in) != 2*len(x) {
				p.Close()
				return nil, fmt.Errorf("%s: input x of %d values, got %d", name, len(in)/2, len(x))
			}
			bonsaiai.EncodeF16(in, x)
			x = nil
		}
		if err := fp.runF16(ctx); err != nil {
			p.Close()
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		prev = fp
	}
	if prev != nil {
		x = make([]float32, len(prev.f16Out())/2)
		bonsaiai.DecodeF16(x, prev.f16Out())
	}
	return x, nil
}
