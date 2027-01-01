package flmdec

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/xdna"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// Persistent mode (the engine's pst_*, qwen4_moe_decode.cpp): one resident run a token. The hub
// polls a command block in the io buffer (P_CMD, through core (0, 4)'s OP_TOPK); each block is a
// phase, entries {ctl, words, address} that point a shim BD at a device address with a length and
// push it, which the host writes and publishes by a sequence number written twice. The host knows
// a phase is done when the last y word of each channel's last unit (a sentinel it wrote) changes.
// The io buffer is read and written through the CPU cache, flushed by hand: a resident run gets
// no syncs.

const (
	IoVY      = 1150848 // the shared down's OP_YX unit, then the shared gate | up's y
	IoMY      = 1165056 // the MoE's y: channel c at c MYCU units
	IoPCmd    = 1277952 // the command block
	IoPSinkH  = 1282688 // the end's OP_SINK header
	IoPSinkY  = 1287424 // the end's (and the capture's) y
	MYCU      = 18      // units of a channel's MoE y: the shared down's 2, then the expert's 16
	shYU      = 2       // units of a chained round's y read back (6144 bytes)
	sentinel  = 0xFFFFFFFF
	cmdSeq    = 4
	cmdN      = 5
	cmdKind   = 6
	cmdE      = 8
	cmdSeqEnd = 1151
	maxE      = 160

	eS2MM    = 1 << 4
	eExpert  = 1 << 10
	eRoute   = 1 << 11
	ePack    = 1 << 12
	eLin     = 1 << 13
	kEndSink = 2

	pPollBD, pSinkBD, pTokBD, pTopKBD = 6, 7, 10, 11
	pstPK                             = 1<<1 | 1<<3 // the BDs the resident run leaves packed
	yBytes                            = YUnit * 4
)

func pctl(col, ch int, bd uint32, flags uint32) uint32 {
	return uint32(col) | uint32(ch)<<3 | bd<<5 | flags
}

// Entry is one command: ctl, the BD's length in words and its device address.
type Entry struct {
	Ctl, Words uint32
	Addr       uint64
}

// Phase is a command block and the sentinels (io offsets) that mark it done.
type Phase struct {
	E    []Entry
	Sent []int
}

// Engine runs the overlay: its program's kernel, the io buffer, the captured device addresses and
// the resident run.
type Engine struct {
	dev  *bonsaiai.Device
	k    *bonsaiai.Kernel
	IO   *bonsaiai.Buffer
	dIO  uint64 // io's device address (captured)
	ioHi uint32 // the raw BD word 2 of io: the bits above the address's 48

	capRun, pstRun *bonsaiai.Run
	capInstr       *bonsaiai.Buffer
	pstInstr       *bonsaiai.Buffer
	dummy          *bonsaiai.Buffer
	fence          bonsaiai.Fence
	on             bool
	seq            uint32
	pk             [8]uint16
}

func instrBuffer(dev *bonsaiai.Device, s *npuseq.Seq) (*bonsaiai.Buffer, int, error) {
	w := s.Words()
	b, err := dev.AllocBuffer(4*len(w), bonsaiai.WithBufferKind(bonsaiai.BufferInstructions))
	if err != nil {
		return nil, 0, err
	}
	for i, v := range w {
		binary.LittleEndian.PutUint32(b.Bytes()[4*i:], v)
	}
	return b, len(w), b.SyncToDevice(0, b.Size())
}

// NewEngine makes the io buffer and the capture's and the resident run's sequences; idle is the
// hub's empty polls before it ends the run itself (the engine's 60000).
func NewEngine(dev *bonsaiai.Device, k *bonsaiai.Kernel, idle uint32) (*Engine, error) {
	return NewEngineIO(dev, k, idle, IoSize)
}

// NewEngineIO is NewEngine with an io buffer of size bytes (at least IoSize): a model's own
// headers and y past Qwen4's (NH's).
func NewEngineIO(dev *bonsaiai.Device, k *bonsaiai.Kernel, idle uint32, size int) (*Engine, error) {
	e := &Engine{dev: dev, k: k}
	var err error
	if size < IoSize {
		return nil, fmt.Errorf("flmdec: an io buffer of %d bytes (%d at least)", size, IoSize)
	}
	if e.IO, err = dev.AllocBuffer(size); err != nil {
		return nil, err
	}
	if e.dummy, err = dev.AllocBuffer(4096); err != nil {
		return nil, err
	}
	b := e.IO.Bytes()
	clear(b)
	binary.LittleEndian.PutUint32(b[IoPCmd:], opTopK) // the poll: OP_TOPK with no logits
	binary.LittleEndian.PutUint32(b[IoPSinkH:], 1)    // OP_SINK of 0 units
	t := b[IoTHDR:]
	binary.LittleEndian.PutUint32(t[0:], opTopK)
	binary.LittleEndian.PutUint32(t[4:], 16)
	if err := e.IO.SyncToDevice(0, size); err != nil {
		return nil, err
	}
	// the capture: column 0's BDs 12-15 on run arguments 0-3, their address words in the top-k's y
	var c npuseq.Seq
	lin := [4]uint32{1, 1, 1, Unit}
	one := [4]uint32{0, 0, 0, 1}
	for kk := uint32(0); kk < 4; kk++ {
		c.Memcpy(1, kk, npuseq.MM2S, shim(0), 12+kk, kk&1, [4]uint32{}, lin, one, -1, 0, false, npuseq.NormalCache, 15, false)
	}
	c.MaskWrite(hub, 0x32038, 1, 1)
	c.Write32(hub, hubArgs+4*4, 0)
	c.Write32(hub, hubArgs+4*15, 3)
	c.Write32(hub, hubStartLock, 1)
	c.Memcpy(4, 0, npuseq.S2MM, shim(0), pTopKBD, 1, [4]uint32{0, 0, 0, IoPSinkY / 4}, [4]uint32{1, 1, 1, YUnit}, one, -1, 0, false, npuseq.NormalCache, 15, true)
	c.Memcpy(1, 0, npuseq.MM2S, shim(0), 2, 1, [4]uint32{0, 0, 0, IoTHDR}, lin, one, -1, 0, false, npuseq.NormalCache, 15, true)
	c.Memcpy(1, 0, npuseq.MM2S, shim(0), 3, 1, [4]uint32{0, 0, 0, IoRY}, [4]uint32{1, 1, 1, 2 * Unit}, one, -1, 0, false, npuseq.NormalCache, 15, true)
	c.Wait(shim(0), npuseq.S2MM, 1)
	var n int
	if e.capInstr, n, err = instrBuffer(dev, &c); err != nil {
		return nil, err
	}
	if e.capRun, err = k.NewRun(); err != nil {
		return nil, err
	}
	e.capRun.SetUint64(0, 3).SetBuffer(1, e.capInstr).SetUint32(2, uint32(n))
	// the resident run: placeholders of every BD the hub programs, column 0's poll, sink and end
	var p npuseq.Seq
	for col := 0; col < 8; col++ {
		for _, bd := range []uint32{0, 2, 4, 5, 12, 13, 14, 15} {
			ch := bd & 1
			if bd < 4 {
				ch = 0
				if bd >= 2 {
					ch = 1
				}
			}
			p.Memcpy(1, 0, npuseq.MM2S, shim(col), bd, ch, [4]uint32{}, lin, one, -1, 0, false, npuseq.NormalCache, 15, false)
		}
		for _, bd := range []uint32{1, 3} {
			ch := uint32(0)
			if bd >= 2 {
				ch = 1
			}
			p.Memcpy(1, 0, npuseq.MM2S, shim(col), bd, ch, [4]uint32{}, [4]uint32{1, 2, 2, 2176}, [4]uint32{0, Unit, 2176, 1}, -1, 0, false, npuseq.NormalCache, 15, false)
		}
		for r := uint32(0); r < 2; r++ {
			p.Memcpy(4, 0, npuseq.S2MM, shim(col), 8+r, r, [4]uint32{}, [4]uint32{1, 1, 1, YUnit}, one, -1, 0, false, npuseq.NormalCache, 15, false)
		}
	}
	p.Memcpy(1, 0, npuseq.MM2S, shim(0), pPollBD, 1, [4]uint32{0, 0, 0, IoPCmd}, lin, one, -1, 0, false, npuseq.NormalCache, 15, false)
	p.Memcpy(1, 0, npuseq.MM2S, shim(0), pSinkBD, 0, [4]uint32{0, 0, 0, IoPSinkH}, lin, one, -1, 0, false, npuseq.NormalCache, 15, false)
	p.Memcpy(4, 0, npuseq.S2MM, shim(0), pTokBD, 0, [4]uint32{0, 0, 0, IoPSinkY / 4}, [4]uint32{1, 1, 1, YUnit}, one, -1, 0, false, npuseq.NormalCache, 15, false)
	p.Memcpy(4, 0, npuseq.S2MM, shim(0), pTopKBD, 1, [4]uint32{}, [4]uint32{1, 1, 1, YUnit}, one, -1, 0, false, npuseq.NormalCache, 15, false)
	p.MaskWrite(hub, 0x32038, 1, 1)
	p.Write32(hub, hubArgs+4*4, 0)
	p.Write32(hub, hubArgs+4*6, idle)
	p.Write32(hub, hubArgs+4*15, 4)
	p.Write32(hub, hubStartLock, 1)
	p.Wait(shim(0), npuseq.S2MM, 0)
	if e.pstInstr, n, err = instrBuffer(dev, &p); err != nil {
		return nil, err
	}
	if e.pstRun, err = k.NewRun(); err != nil {
		return nil, err
	}
	e.pstRun.SetUint64(0, 3).SetBuffer(1, e.pstInstr).SetUint32(2, uint32(n)).SetBuffer(3, e.IO).SetBuffer(4, e.dummy)
	return e, e.pstRun.Err()
}

// Capture returns the device addresses of x, y and z (the resident run's entries name buffers by
// them) and sets io's (the same every time).
func (e *Engine) Capture(ctx context.Context, x, y, z *bonsaiai.Buffer) ([3]uint64, error) {
	var out [3]uint64
	e.capRun.SetBuffer(3, e.IO).SetBuffer(4, x).SetBuffer(5, y).SetBuffer(6, z)
	if err := e.capRun.Run(ctx); err != nil {
		return out, err
	}
	if err := e.IO.SyncFromDevice(IoPSinkY, yBytes); err != nil {
		return out, err
	}
	w := e.IO.Bytes()[IoPSinkY:]
	word := func(i int) uint32 { return binary.LittleEndian.Uint32(w[4*i:]) }
	io := uint64(word(1))<<32 | uint64(word(0))
	if e.dIO != 0 && io != e.dIO {
		return out, fmt.Errorf("flmdec: io's device address %x, was %x", io, e.dIO)
	}
	e.dIO, e.ioHi = io, word(1)
	for k := range out {
		out[k] = uint64(word(2*k+3))<<32 | uint64(word(2*k+2))
	}
	return out, nil
}

// DIO is io's captured device address.
func (e *Engine) DIO() uint64 { return e.dIO }

func (e *Engine) flush(off, n int) { xdna.FlushCPU(e.IO.Bytes()[off : off+n]) }

func (e *Engine) word(off int) uint32 { return binary.LittleEndian.Uint32(e.IO.Bytes()[off:]) }

func (e *Engine) put(off int, v uint32) { binary.LittleEndian.PutUint32(e.IO.Bytes()[off:], v) }

// Start starts the resident run (a token's first phase starts it).
func (e *Engine) Start() error {
	for i := 0; i < YUnit; i++ {
		e.put(IoPSinkY+4*i, sentinel)
	}
	e.flush(IoPSinkY, yBytes)
	e.put(IoPCmd+4*cmdSeq, 0)
	e.put(IoPCmd+4*cmdSeqEnd, 0)
	e.flush(IoPCmd, Unit)
	e.seq = 0
	for i := range e.pk {
		e.pk[i] = pstPK
	}
	f, err := e.pstRun.Submit()
	if err != nil {
		return err
	}
	e.fence, e.on = f, true
	return nil
}

// Issue publishes a phase (kind 0, or kEndSink).
func (e *Engine) Issue(p *Phase, kind uint32) {
	for _, s := range p.Sent {
		e.put(s, sentinel)
		e.flush(s, 4)
	}
	if len(p.E) > maxE {
		panic(fmt.Sprintf("flmdec: %d entries in a phase", len(p.E)))
	}
	base := IoPCmd + 4*cmdE
	for i, en := range p.E {
		ctl := en.Ctl
		if ctl&eRoute == 0 {
			bit := uint16(1) << (ctl >> 5 & 15)
			pk := &e.pk[ctl&7]
			if ctl&ePack != 0 {
				if *pk&bit != 0 {
					ctl &^= ePack
				}
				*pk |= bit
			} else if *pk&bit != 0 {
				ctl |= eLin
				*pk &^= bit
			}
		}
		e.put(base+16*i, ctl)
		e.put(base+16*i+4, en.Words)
		e.put(base+16*i+8, uint32(en.Addr))
		e.put(base+16*i+12, e.ioHi&0xFFFF0000|uint32(en.Addr>>32)&0xFFFF)
	}
	e.put(IoPCmd+4*cmdN, uint32(len(p.E)))
	e.put(IoPCmd+4*cmdKind, kind)
	e.flush(IoPCmd, 4*(cmdE+4*len(p.E)))
	e.seq++
	e.put(IoPCmd+4*cmdSeq, e.seq)
	e.put(IoPCmd+4*cmdSeqEnd, e.seq)
	e.flush(IoPCmd+4*cmdSeq, 4)
	e.flush(IoPCmd+4*cmdSeqEnd, 4)
}

func (e *Engine) sinkIn() bool {
	e.flush(IoPSinkY, yBytes)
	return e.word(IoPSinkY) != sentinel || e.word(IoPSinkY+yBytes-4) != sentinel
}

// errEnded is a phase not run: the hub's watchdog had ended the run.
var errEnded = errors.New("flmdec: the resident run had ended")

// Wait waits for the phase's sentinels.
func (e *Engine) Wait(p *Phase, d time.Duration) error {
	end := time.Now().Add(d)
	pend := uint64(1)<<len(p.Sent) - 1
	if len(p.Sent) >= 64 {
		pend = ^uint64(0)
	}
	for n := 0; pend != 0; n++ {
		for m := pend; m != 0; m &= m - 1 {
			e.flush(p.Sent[bits.TrailingZeros64(m)], 4)
		}
		for m := pend; m != 0; m &= m - 1 {
			i := bits.TrailingZeros64(m)
			if e.word(p.Sent[i]) != sentinel {
				pend &^= 1 << i
			}
		}
		if pend != 0 && n&63 == 63 {
			if e.sinkIn() {
				return errEnded
			}
			if time.Now().After(end) {
				return fmt.Errorf("flmdec: a phase not done in %v", d)
			}
		}
	}
	return nil
}

// Exec runs phases in turn on the resident run, starting it (again, after the watchdog) as needed.
func (e *Engine) Exec(ctx context.Context, phases ...*Phase) error {
	for _, p := range phases {
		for attempt := 0; ; attempt++ {
			if !e.on {
				if err := e.Start(); err != nil {
					return err
				}
			}
			e.Issue(p, 0)
			err := e.Wait(p, 2*time.Second)
			if err == nil {
				break
			}
			if errors.Is(err, errEnded) && attempt == 0 {
				if err := e.reap(ctx); err != nil {
					return err
				}
				continue
			}
			return err
		}
	}
	return nil
}

func (e *Engine) reap(ctx context.Context) error {
	e.on = false
	return e.fence.Wait(ctx)
}

// End ends the resident run (K_END_SINK) and reaps it.
func (e *Engine) End(ctx context.Context) error {
	if !e.on {
		return nil
	}
	e.Issue(&Phase{}, kEndSink)
	end := time.Now().Add(time.Second)
	for !e.sinkIn() {
		if time.Now().After(end) {
			return errors.New("flmdec: the resident run's end did not come")
		}
	}
	return e.reap(ctx)
}

// RoundPhase is a dense round as a phase (round_phase): weights at device address wa, y at yOff
// of io; yx > 0 chains it (the OP_YX unit at yxHdr, the first round's y at yh).
func (e *Engine) RoundPhase(r *Round, wa uint64, yOff, yx, yxHdr, yh int) *Phase {
	p := &Phase{}
	for c := 0; c < Channels; c++ {
		col, rr := c%8, c/8
		s := c / r.CPS
		if yx > 0 {
			p.E = append(p.E, Entry{pctl(col, rr, uint32(2*rr), 0), Unit / 4, e.dIO + uint64(yxHdr)},
				Entry{pctl(col, rr, uint32(4+rr), 0), uint32(yx * Unit / 4), e.dIO + uint64(yh)})
		} else {
			p.E = append(p.E, Entry{pctl(col, rr, uint32(2*rr), 0), uint32(r.XU * Unit / 4), e.dIO + uint64(IoHDR+s*r.XU*Unit)})
		}
		a := wa + uint64(r.WOff+c*r.WCh)
		if r.Packed {
			p.E = append(p.E, Entry{pctl(col, rr, uint32(2*rr+1), ePack), r.PkWords, a})
		} else {
			p.E = append(p.E, Entry{pctl(col, rr, uint32(12+rr), 0), uint32(r.WCh / 4), a})
		}
		p.Sent = append(p.Sent, yOff+(c*r.G+r.G-1)*yBytes+95*4)
	}
	for c := 0; c < Channels; c++ {
		col, rr := c%8, c/8
		p.E = append(p.E, Entry{pctl(col, rr, uint32(8+rr), eS2MM), uint32(r.G * YUnit), e.dIO + uint64(yOff+c*r.G*yBytes)})
	}
	return p
}

// HcPhases is a gated-residual mixer's two phases: down (y at IoYH), then up chained (OP_YX at
// IoUHDR, written once by WriteYXHeader).
func (e *Engine) HcPhases(down, up *Round, wa uint64) []*Phase {
	return []*Phase{e.RoundPhase(down, wa, IoYH, 0, 0, 0), e.RoundPhase(up, wa, IoYD, shYU, IoUHDR, IoYH)}
}

// MoEPhases is a layer's MoE as two phases (moe_task): the shared gate | up and the router, then the
// top-k, the shared down chained, the route and the experts. lb, gu and dn: the device addresses of
// the layer's buffer and its experts' buffers. The OP_YX unit at IoVY is written once
// (m.SHD.WriteYXHeader(io, IoVY, m.SHGU, true)).
func (e *Engine) MoEPhases(m *MoE, lb, gu, dn uint64) []*Phase {
	rt := e.RoundPhase(m.SHGU, lb, IoVY+Unit, 0, 0, 0)
	for c := 0; c < Channels; c++ {
		col, r := c%8, c/8
		rt.E = append(rt.E, Entry{pctl(col, r, uint32(14+r), eS2MM), YUnit, e.dIO + uint64(IoRY+c*yBytes)},
			Entry{pctl(col, r, uint32(4+r), 0), 2 * Unit / 4, e.dIO + IoRHDR},
			Entry{pctl(col, r, uint32(12+r), 0), 16 * Unit / 4, lb + uint64(m.RouterOff+c*16*Unit)})
		rt.Sent = append(rt.Sent, IoRY+c*yBytes+95*4)
	}
	ex := &Phase{}
	ex.E = append(ex.E, Entry{pctl(0, 1, pTopKBD, eS2MM), YUnit, e.dIO + IoTY},
		Entry{pctl(0, 1, 2, 0), Unit / 4, e.dIO + IoTHDR},
		Entry{pctl(0, 1, 5, 0), 2 * Unit / 4, e.dIO + IoRY})
	ex.Sent = append(ex.Sent, IoTY+95*4)
	for c := 0; c < Channels; c++ {
		col, r := c%8, c/8
		hdr := uint32(0)
		if r == 1 {
			hdr = 4
		}
		ex.E = append(ex.E, Entry{pctl(col, r, uint32(8+r), eS2MM), MYCU * YUnit, e.dIO + uint64(IoMY+c*MYCU*yBytes)},
			Entry{pctl(col, r, hdr, 0), (1 + shYU) * Unit / 4, e.dIO + IoVY},
			Entry{pctl(col, r, uint32(2*r+1), ePack), m.SHD.PkWords, lb + uint64(m.SHD.WOff+c*m.SHD.WCh)},
			Entry{pctl(col, r, uint32(12+r), 0), Unit / 4, e.dIO + IoEHDR})
		ex.Sent = append(ex.Sent, IoMY+((c+1)*MYCU-1)*yBytes+95*4)
	}
	ex.E = append(ex.E, Entry{eRoute, 0, 0})
	for c := 0; c < Channels; c++ {
		col, r := c%8, c/8
		bd := uint32(14)
		if r == 1 {
			bd = 2
		}
		ex.E = append(ex.E, Entry{pctl(col, r, bd, eExpert), GUHalf / 4, gu + uint64(r*GUHalf)})
	}
	for c := 0; c < Channels; c++ {
		col, r := c%8, c/8
		bd := uint32(15)
		if r == 1 {
			bd = 5
		}
		ex.E = append(ex.E, Entry{pctl(col, r, bd, eExpert), DNHalf / 4, dn + uint64(r*DNHalf)})
	}
	return []*Phase{rt, ex}
}

// MoEResult reads a persistent MoE's top-k and output (as Result: the y at IoMY, the shared down's
// 2 units then the expert's 16 a channel).
func (m *MoE) MoEResult(io []byte, sg float32, out []float32) (ids [Top]int32, w [Top]float32) {
	for k := 0; k < Top; k++ {
		ids[k] = int32(binary.LittleEndian.Uint32(io[IoTY+4*k:]))
		w[k] = f32At(io, IoTY+4*(Top+k))
	}
	m.SHD.Gather(io, IoMY, MYCU, out)
	for d := range out[:Hidden] {
		out[d] *= sg
	}
	for k := 0; k < Top; k++ {
		for r := 0; r < 2; r++ {
			y := IoMY + ((k+8*r)*MYCU+m.SHD.G)*yBytes
			for g := 0; g < 16; g++ {
				f32.Axpy(out[1024*r+64*g:1024*r+64*g+64], w[k], unsafe.Slice((*float32)(unsafe.Pointer(&io[y+g*YUnit*4])), 64))
			}
		}
	}
	return ids, w
}

// Close frees the engine's runs and buffers.
func (e *Engine) Close() error {
	var errs []error
	for _, r := range []*bonsaiai.Run{e.capRun, e.pstRun} {
		if r != nil {
			errs = append(errs, r.Close())
		}
	}
	for _, b := range []*bonsaiai.Buffer{e.capInstr, e.pstInstr, e.IO, e.dummy} {
		if b != nil {
			errs = append(errs, b.Close())
		}
	}
	return errors.Join(errs...)
}
