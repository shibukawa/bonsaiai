package flmdec

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/xdna"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// Prefill runs products on the prefill overlay: x and y (bf16 rows) are two buffers of its own
// that the products take in turn (A, B: a product's y is the next one's x where the host changes
// nothing between them), the weights the caller's (a layer's buffer, an experts' table).
type Prefill struct {
	dev   *bonsaiai.Device
	A, B  *bonsaiai.Buffer
	instr *bonsaiai.Buffer
	run   *bonsaiai.Run
	seq   npuseq.Seq
	cache map[dqKey][]uint32 // a dense product's sequence by its round and rows: the same for every layer
	Runs  int                // runs so far
	// Waited is the time its runs waited for their turn so far
	Waited time.Duration
	// turn, where set (several runners on one kernel), is held through a run: a channel of one
	// place, so that the runner that has waited takes the kernel when a run ends, not the one
	// that just had it (a mutex lets its last holder in again first)
	turn chan struct{}
}

// dqKey is what a dense product's sequence depends on.
type dqKey struct {
	w           DQWeights
	rows, pitch uint32
	din         uint32
	act         int
	x, y        Place
	blocks      bool // the switch in block writes, the mem tiles left as they are (Product)
}

// Place is rows' place in the runner's buffers: A (Arg 0) or B (1), Off bytes into it (a multiple
// of 4).
type Place struct {
	Arg uint32
	Off int
}

// at is the place Off bytes further.
func (p Place) at(off int) Place { return Place{p.Arg, p.Off + off} }

// prefillInstr is the instruction buffer's bytes: the switch (96 KB) and a layer's experts' jobs
// (about 2 KB a job).
const prefillInstr = 4 << 20

// NewPrefill makes the runner on the prefill overlay's kernel k with A and B of bytes each.
func NewPrefill(dev *bonsaiai.Device, k *bonsaiai.Kernel, bytes int) (*Prefill, error) {
	return NewPrefillAB(dev, k, bytes, bytes)
}

// NewPrefillAB is NewPrefill with A of a bytes and B of b.
func NewPrefillAB(dev *bonsaiai.Device, k *bonsaiai.Kernel, a, b int) (*Prefill, error) {
	p := &Prefill{dev: dev, cache: map[dqKey][]uint32{}}
	var err error
	if p.A, err = dev.AllocBuffer(a); err != nil {
		return nil, err
	}
	if p.B, err = dev.AllocBuffer(b); err != nil {
		return nil, err
	}
	if p.instr, err = dev.AllocBuffer(prefillInstr, bonsaiai.WithBufferKind(bonsaiai.BufferInstructions)); err != nil {
		return nil, err
	}
	if p.run, err = k.NewRun(); err != nil {
		return nil, err
	}
	return p, nil
}

// Close frees the runner's run and buffers.
func (p *Prefill) Close() error {
	var errs []error
	if p.run != nil {
		errs = append(errs, p.run.Close())
	}
	for _, b := range []*bonsaiai.Buffer{p.instr, p.A, p.B} {
		if b != nil {
			errs = append(errs, b.Close())
		}
	}
	return errors.Join(errs...)
}

// Run runs the jobs (GenDQSeq) on the weights in w: x read from buffer x, y written to buffer y
// (A and B). The caller writes x and flushes it (Flush) before, and reads y after (Read).
func (p *Prefill) Run(ctx context.Context, y, x, w *bonsaiai.Buffer, jobs []DQJob, din uint32, format, act int) error {
	if err := GenDQSeq(&p.seq, true, jobs, din, format, act); err != nil {
		return err
	}
	return p.submit(ctx, y, x, w, p.seq.Words())
}

// RunDense runs one dense product of rows rows (its sequence kept: the weights' buffer is the
// run's argument, so every layer's is the same).
func (p *Prefill) RunDense(ctx context.Context, y, x, w *bonsaiai.Buffer, dq DQWeights, rows, pitch, din uint32, act int) error {
	key := dqKey{w: dq, rows: rows, pitch: pitch, din: din, act: act}
	words, ok := p.cache[key]
	if !ok {
		var s npuseq.Seq
		if err := GenDQSeq(&s, true, []DQJob{{Rows: rows, YPitch: pitch, W: dq}}, din, FmtQ8, act); err != nil {
			return err
		}
		words = s.Words()
		p.cache[key] = words
	}
	return p.submit(ctx, y, x, w, words)
}

// Product runs one dense product of rows rows between places of A and B (its sequence kept: the
// weights' buffer is the run's argument, so every layer's is the same): x's rows of din at x, y's
// of pitch at y.
func (p *Prefill) Product(ctx context.Context, w *bonsaiai.Buffer, dq DQWeights, rows, pitch, din uint32, act int, x, y Place) error {
	key := dqKey{dq, rows, pitch, din, act, x, y, true}
	words, ok := p.cache[key]
	if !ok {
		var s npuseq.Seq
		r := DQRun{Switch: SwitchBlocks, Stages: []DQStage{{Y: y.Arg, X: x.Arg, W: 2, Din: din, Fmt: FmtQ8, Act: act,
			Jobs: []DQJob{{Rows: rows, XOff: x.Off / 2, YOff: y.Off / 2, YPitch: pitch, W: dq}}}}}
		if err := GenDQRun(&s, &r); err != nil {
			return err
		}
		words = s.Words()
		p.cache[key] = words
	}
	return p.submitArgs(ctx, words, p.A, p.B, w)
}

// RunStages runs r: its stages' buffers the run's arguments 0 A, 1 B, then bufs (2 and up).
func (p *Prefill) RunStages(ctx context.Context, r *DQRun, bufs ...*bonsaiai.Buffer) error {
	if err := GenDQRun(&p.seq, r); err != nil {
		return err
	}
	return p.submitArgs(ctx, p.seq.Words(), append([]*bonsaiai.Buffer{p.A, p.B}, bufs...)...)
}

// RunWords runs a sequence as it is (its header first), the run's buffers y, x and w.
func (p *Prefill) RunWords(ctx context.Context, y, x, w *bonsaiai.Buffer, words []uint32) error {
	return p.submit(ctx, y, x, w, words)
}

func (p *Prefill) submit(ctx context.Context, y, x, w *bonsaiai.Buffer, words []uint32) error {
	return p.submitArgs(ctx, words, y, x, w)
}

// submitArgs runs words with bufs the run's buffer arguments in order (at most 5).
func (p *Prefill) submitArgs(ctx context.Context, words []uint32, bufs ...*bonsaiai.Buffer) error {
	if 4*len(words) > p.instr.Size() {
		return fmt.Errorf("flmdec: a prefill run of %d instruction words", len(words))
	}
	if len(bufs) > 5 {
		return fmt.Errorf("flmdec: a prefill run of %d buffers", len(bufs))
	}
	b := unsafe.Slice((*uint32)(unsafe.Pointer(&p.instr.Bytes()[0])), len(words))
	copy(b, words)
	if err := p.instr.SyncToDevice(0, 4*len(words)); err != nil {
		return err
	}
	p.run.SetUint64(0, 3).SetBuffer(1, p.instr).SetUint32(2, uint32(len(words)))
	for i, buf := range bufs {
		p.run.SetBuffer(3+i, buf)
	}
	if err := p.run.Err(); err != nil {
		return err
	}
	p.Runs++
	if p.turn != nil {
		t0 := time.Now()
		p.turn <- struct{}{}
		p.Waited += time.Since(t0)
		defer func() { <-p.turn }()
	}
	return p.run.Run(ctx)
}

// flushBytes writes back and drops b's cache lines (what the host wrote the device's to read, what
// the device wrote the host's), a megabyte and more over the CPUs: a pass flushes some 180 MB a
// layer, 3 ms of it on one core.
func flushBytes(b []byte) {
	const part = 256 << 10
	if len(b) < 4*part {
		xdna.FlushCPU(b)
		return
	}
	n := min(runtime.NumCPU(), len(b)/part)
	per := (len(b)/n + 63) &^ 63
	var wg sync.WaitGroup
	for o := 0; o < len(b); o += per {
		wg.Add(1)
		go func(o int) {
			defer wg.Done()
			xdna.FlushCPU(b[o:min(len(b), o+per)])
		}(o)
	}
	wg.Wait()
}

// Flush makes b's first n bytes the device's to read; Read the device's writes of b's first n
// bytes the host's.
func Flush(b *bonsaiai.Buffer, n int) { flushBytes(b.Bytes()[:n]) }

func Read(b *bonsaiai.Buffer, n int) []byte {
	v := b.Bytes()[:n]
	flushBytes(v)
	return v
}

// DQ is the weights of a dense round in buffer bytes at base (the round's own WOff added): what a
// prefill job reads of it. reps 2 for a round of 256 in-features (x padded to 512).
func (r *Round) DQ(base int) DQWeights {
	w := DQWeights{Fmt: FmtQ8, Base: base + r.WOff, U: uint32(r.U), S: uint32(r.S), NC: uint32(r.NC), NB: uint32(r.NB),
		G: uint32(r.G), WCh: r.WCh, Reps: 1}
	if r.K == 256 {
		w.Reps = 2
	}
	return w
}
