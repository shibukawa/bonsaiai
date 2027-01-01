package flmdec

import (
	"encoding/binary"
	"fmt"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/llm/flmdec/overlay"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// The prefill overlay (AMD FastFlowLM's FLM_Xclbin/Qwen4/prefill_overlay, built as it is): one op,
// a dequantizing matrix product on all 32 cores, y = x W^T for rows of x at once with W read in
// place from the decode overlay's units (the dense rounds' Q8_0 half blocks, the experts' Q4_K
// blocks). This file is its host side (host/overlay_host.hpp) in Go: the instruction sequence of a
// run, checked word for word against FastFlowLM's (testdata/prefill_gold.bin).
//
// A run is the op switch (the routes, BDs, locks and chain starts the base xclbin does not hold:
// overlay.Qwen4PrefillSwitch, FastFlowLM's gen_switch), each core's RTP block and "go", then the
// jobs' shim DMAs. On this driver the array's configuration does not last from one run to the
// next (a run that relies on the one before times out), so every run switches, as FastFlowLM does
// on its HRX runtime.

const (
	dqRTPAddr  = 64768 // every core's RTP block
	dqRTPOp    = 0
	dqRTPCalls = 1
	dqRTPSw    = 2
	dqRTPKDivK = 4
	dqRTPM     = 5
	dqRTPAct   = 6
	dqRTPFmt   = 7
	dqOp       = 1
	dqOpLock   = 0x1F000 + 16*15 // a core's lock 15: the op lock
	dqCtrlRst  = 0x2             // a DMA channel's reset
	dqRows     = 4               // core rows
	dqCols     = 8
	dqKTile    = 512 // in-features a tile of x

	// ActGLU is y = silu(gate) up: 32 channels an array column. FmtQ4K and FmtQ8 the units.
	ActNone = 0
	ActGLU  = 3
	FmtQ4K  = 0
	FmtQ8   = 1
)

// DQWeights says where a job's weights are (overlay_host.hpp's dq_weights). An array column
// computes one group a pass: 64 output rows, or with the GLU 32 channels (32 gate rows and the 32
// up rows). Its stream is, a 256-column block at a time, the group's units: Q4_K 2 units of 32
// rows (GLU: gate, up), Q8_0 4 of 16 (GLU: gate, gate, up, up).
type DQWeights struct {
	Fmt  int
	Base int // bytes into the weight buffer
	// Q4_K: group q is GUnits contiguous units at Base + q GUnits Unit (FastFlowLM's tables: the
	// experts' down, [h 2][g 16][cb 2][2 row blocks]) ...
	GUnits uint32
	// ... or with GateUp bonsaiai's gate | up table (GUUnit: a half's [pair 4][cb 8][block 2][gate,
	// up]): group q = 8 h + g is the 8 column blocks' gate and up units, 4 units apart
	GateUp bool
	// Q8_0, a dense round (Plan, Pack): U units of 16 rows, the columns in S splits of NC blocks;
	// channel c at Base + c WCh holds G groups of NB units
	U, S, NC, NB, G uint32
	WCh             int
	Reps            uint32 // 2: K 256, each split's stream twice (x zero past column 256)
	// Ch is a Q8 round's channels (0: 16, 16/S a split; Sub's few, one split)
	Ch uint32
	// ExtraCB column blocks more are streamed past a group's own (the units after them, whatever
	// they hold: x is zero there), for in-features padded to a multiple of 512 (Nemotron-H's 2816,
	// 3840); the buffer must hold them past its last group
	ExtraCB uint32
}

func (w *DQWeights) groups(glu bool) uint32 {
	if w.Fmt == FmtQ4K {
		return 0
	}
	if glu {
		return w.U / 4
	}
	return (w.U + 3) / 4
}

// DQJob is one product of a run: y[Row .. Row + covered][its passes' columns] = x[Row ..][Din] W^T,
// covered = DQRows(Rows) (the rows past Rows are computed on what x holds there, and written).
type DQJob struct {
	Row, Rows uint32
	Groups    uint32 // output groups (64 rows, GLU 32 channels), in passes of 8; 0: all of W's
	XOff      int    // bf16 elements into x (row Row at XOff + Row Din)
	YOff      int    // bf16 elements into y
	YPitch    uint32 // bf16 elements a row of y: at least the passes' columns
	W         DQWeights
}

// DQStage is a run's products of one kind, back to back: its buffers among the run's arguments (0
// to 4), its in-features (a multiple of 512), units and activation. A run of several stages keeps
// the host out between them: a stage's y is a later one's x.
type DQStage struct {
	Y, X, W  uint32
	Din      uint32
	Fmt, Act int
	Jobs     []DQJob
}

// How a run starts (DQRun.Switch): without the op switch, with it as FastFlowLM writes it (a
// command a register), or with it in block writes (the same writes in the same order, registers
// that follow each other one command: 0.14 ms a run in place of 0.27).
const (
	SwitchNone = iota
	SwitchFLM
	SwitchBlocks
)

// DQRun is a run's sequence: its start, its stages, and whether the mem tiles are left as the
// switch loads them (FastFlowLM's, for a run without the switch after it).
type DQRun struct {
	Switch  int
	Restore bool
	Stages  []DQStage
}

type dqGeometry struct{ blocks, m, covered uint32 }

// dqGeo is the blocks of 4 core rows x m rows that cover rows (rtm_pick_geometry).
func dqGeo(rows uint32) dqGeometry {
	g := dqGeometry{blocks: (rows + 511) / 512}
	g.m = 16 * ((rows + g.blocks*64 - 1) / (g.blocks * 64))
	g.covered = g.blocks * 4 * g.m
	if g.blocks*512-g.covered < 128 { // a re-arm costs about 50 us: whole blocks are faster
		g.m, g.covered = 128, g.blocks*512
	}
	return g
}

// DQRows is the rows a product of rows rows computes: its x and y span them.
func DQRows(rows int) int { return int(dqGeo(uint32(rows)).covered) }

type wDMA struct {
	off          int
	size, stride [4]uint32
}

// wGroup is the weight DMAs (at most 2, in stream order) of group q, bytes.
func (w *DQWeights) wGroup(q uint32, glu bool) ([]wDMA, error) {
	lin := wDMA{size: [4]uint32{1, 1, 1, 0}, stride: [4]uint32{0, 0, 0, 1}}
	if w.Fmt == FmtQ4K {
		d := lin
		if w.GateUp {
			// the group's 8 column blocks: gate and up, a pair 4 units after the one before; a unit
			// (1184 words) is longer than a BD's row (1023), so in halves
			h, g := q/8, q%8
			d.off = w.Base + int((h*64+(g/2)*16+g%2)*2)*Unit
			d.size = [4]uint32{1, 8, 4, Unit / 2}
			d.stride = [4]uint32{0, 4 * Unit, Unit / 2, 1}
			return []wDMA{d}, nil
		}
		d.off = w.Base + int(q*w.GUnits)*Unit
		d.size[3] = (w.GUnits + 2*w.ExtraCB) * Unit
		return []wDMA{d}, nil
	}
	cps, perCh := 16/w.S, w.G*w.NB
	if w.Ch > 0 {
		cps = w.Ch
	}
	var u [4]uint32
	for k := uint32(0); k < 4; k++ {
		switch {
		case !glu:
			u[k] = 4*q + k
		case k < 2:
			u[k] = 2*q + k
		default:
			u[k] = w.U/2 + 2*q + k - 2
		}
	}
	if u[3] >= cps*perCh {
		return nil, fmt.Errorf("flmdec: a Q8 group past the round's units")
	}
	var a [4]int
	for k := range a {
		c0, g, b := u[k]/perCh, u[k]/w.NB%w.G, u[k]%w.NB
		a[k] = w.Base + int(c0)*w.WCh + int(g*w.NC*w.NB+b)*Unit
	}
	// runs of L consecutive units, equally spaced
	L, delta := 0, 0
	for _, cand := range []int{4, 2, 1} {
		ok := true
		for k := 1; k < 4 && ok; k++ {
			if k%cand != 0 {
				ok = a[k] == a[k-1]+Unit
			}
		}
		d := 0
		if cand < 4 {
			d = a[cand] - a[0]
		}
		for k := cand; k < 4 && ok; k += cand {
			ok = a[k] > a[k-cand] && a[k]-a[k-cand] == d
		}
		if ok {
			L, delta = cand, d
			break
		}
	}
	if L == 0 {
		return nil, fmt.Errorf("flmdec: a Q8 group the shim DMA cannot stream (the round's nb %d)", w.NB)
	}
	d := lin
	if L == 4 && w.NB == 4 {
		d.size[3] = (w.NC + w.ExtraCB) * 4 * Unit // the column blocks follow each other
	} else if w.ExtraCB > 0 {
		return nil, fmt.Errorf("flmdec: padded in-features of a round of nb %d", w.NB)
	} else {
		d.size = [4]uint32{w.NC, uint32(4 / L), uint32(2 * L), Unit / 2}
		d.stride = [4]uint32{w.NB * Unit, uint32(delta), Unit / 2, 1}
		if delta/4 >= 1<<20 {
			return nil, fmt.Errorf("flmdec: a Q8 run's stride out of range")
		}
	}
	var out []wDMA
	reps := max(w.Reps, 1)
	for s := uint32(0); s < w.S; s++ {
		for r := uint32(0); r < reps; r++ {
			if len(out) == 2 {
				return nil, fmt.Errorf("flmdec: more than 2 weight DMAs a column")
			}
			x := d
			x.off = a[0] + int(s*cps)*w.WCh
			out = append(out, x)
		}
	}
	return out, nil
}

// wRepeat makes a linear weight DMA reps repeats, each step bytes further (w_repeat): its words as
// rows of the largest length a BD wraps.
func wRepeat(d *wDMA, reps, step uint32) error {
	words := d.size[3] / 4
	n := min(uint32(1024), words/2)
	for n > 1 && words%n != 0 {
		n--
	}
	if d.size[0] != 1 || d.size[1] != 1 || d.size[2] != 1 || d.size[3]%4 != 0 || n < 1 || words/n > 1024 {
		return fmt.Errorf("flmdec: a weight DMA that cannot repeat")
	}
	d.size[0], d.size[2], d.size[3] = reps, words/n, 4*n
	d.stride[0], d.stride[2] = step, 4*n
	return nil
}

var dqSwitch = switchWords()

// switchWords is the op switch's commands (overlay.Qwen4PrefillSwitch without its header) and
// their count.
func switchWords() (sw struct {
	words []uint32
	n     int
}) {
	b := overlay.Qwen4PrefillSwitch
	if len(b) < 16 || len(b)%4 != 0 {
		panic("flmdec: the prefill overlay's switch")
	}
	sw.n = int(binary.LittleEndian.Uint32(b[8:]))
	sw.words = make([]uint32, len(b)/4-4)
	for i := range sw.words {
		sw.words[i] = binary.LittleEndian.Uint32(b[16+4*i:])
	}
	return
}

var dqSwitchBlocks = switchBlocks()

// switchBlocks is the op switch with each run of writes to registers that follow each other as
// one block write (at most 64 registers a command): what the firmware does is the same writes in
// the same order.
func switchBlocks() (sw struct {
	words []uint32
	n     int
}) {
	raw := dqSwitch.words
	last, end := -1, uint32(0) // the block write being extended and the address after it
	for i := 0; i < len(raw); {
		switch raw[i] & 0xff {
		case 0: // write: op, 0, address, 0, value, bytes
			addr, v := raw[i+2], raw[i+4]
			if last >= 0 && addr == end && sw.words[last+3] < 4*(4+64) {
				sw.words = append(sw.words, v)
				sw.words[last+3] += 4
			} else {
				last = len(sw.words)
				sw.words = append(sw.words, 1, 0, addr, 5*4, v)
				sw.n++
			}
			end = addr + 4
			i += 6
		case 3: // mask write
			sw.words = append(sw.words, raw[i:i+7]...)
			sw.n++
			last = -1
			i += 7
		default:
			panic("flmdec: the prefill overlay's switch holds another command")
		}
	}
	return
}

func coreTile(r, c int) npuseq.Tile { return npuseq.Tile{Col: uint32(c), Row: uint32(r + 2)} }

// Mem tile registers the re-arm rewrites (overlay_host.hpp; tools/check_memtile_bds.py checks them
// in FastFlowLM's build).
const (
	mtBDBase, mtBDStride     = 0xA0000, 0x20
	mtLockBase, mtLockStride = 0xC0000, 0x10
	rtmPlain, rtmGLU, rtmRst = 0, 1, 2
)

var (
	mtXCh     = [][2]uint32{{0xA0600, 0}, {0xA0630, 2}}
	mtYCh     = [][2]uint32{{0xA0608, 24}, {0xA0610, 6}, {0xA0618, 26}, {0xA0620, 8}, {0xA0638, 28}}
	mtXS2MM   = []uint32{0, 1}
	mtXMM2S   = []uint32{2, 3, 4, 5}
	mtYS2MM   = []uint32{6, 7, 8, 9, 24, 25, 26, 27}
	mtYMM2S   = []uint32{28, 29}
	mtXLockIn = []uint32{2, 0, 0, 0, 0}
	mtYLockIn = []uint32{4, 4, 0, 0}
)

// rearm puts the mem tiles' x and y paths on m rows a core row (rtm_rearm): the channels reset,
// their locks put back, the lengths rewritten, the chains started again.
func rearm(s *npuseq.Seq, m uint32, ymode int) {
	bdWord := func(bd, word uint32) uint32 { return mtBDBase + mtBDStride*bd + 4*word }
	glu := ymode == rtmGLU
	for col := uint32(0); col < dqCols; col++ {
		mt := npuseq.Tile{Col: col, Row: 1}
		hasX := col%2 == 0 // the x of core row r enters through mem tile 2 r
		if hasX {
			for _, c := range mtXCh {
				s.Write32(mt, c[0], dqCtrlRst)
			}
		}
		for _, c := range mtYCh {
			s.Write32(mt, c[0], dqCtrlRst)
		}
		if hasX {
			for i := uint32(0); i < 5; i++ {
				s.Write32(mt, mtLockBase+mtLockStride*i, 63)
				s.Write32(mt, mtLockBase+mtLockStride*i, mtXLockIn[i])
			}
		}
		for i := uint32(0); i < 4; i++ {
			s.Write32(mt, mtLockBase+mtLockStride*(5+i), 63)
			s.Write32(mt, mtLockBase+mtLockStride*(5+i), mtYLockIn[i])
		}
		if hasX {
			for _, bd := range mtXS2MM {
				s.Write32(mt, bdWord(bd, 0), m*256)
			}
			for _, bd := range mtXMM2S {
				s.Write32(mt, bdWord(bd, 0), m*128)
			}
		}
		for _, bd := range mtYS2MM {
			if glu {
				s.Write32(mt, bdWord(bd, 0), m*16)
			} else {
				s.Write32(mt, bdWord(bd, 0), m*32)
			}
			if ymode != rtmPlain {
				if glu {
					s.Write32(mt, bdWord(bd, 4), 4<<17|3)
				} else {
					s.Write32(mt, bdWord(bd, 4), 8<<17|3)
				}
			}
		}
		for _, bd := range mtYMM2S {
			if glu {
				s.Write32(mt, bdWord(bd, 0), m*64)
			} else {
				s.Write32(mt, bdWord(bd, 0), m*128)
			}
			if ymode != rtmPlain {
				if glu {
					s.Write32(mt, bdWord(bd, 2), 16<<17)
				} else {
					s.Write32(mt, bdWord(bd, 2), 32<<17)
				}
			}
			s.Write32(mt, bdWord(bd, 4), m<<17|0x1F)
		}
		if hasX {
			for _, c := range mtXCh {
				s.Write32(mt, c[0], 0)
				s.Write32(mt, c[0]+4, c[1])
			}
		}
		for _, c := range mtYCh {
			s.Write32(mt, c[0], 0)
			s.Write32(mt, c[0]+4, c[1])
		}
	}
}

// GenDQSeq writes a run's sequence into s (gen_dq_seq): the jobs back to back (run arguments 0 y,
// 1 x, 2 the weights), all of Din in-features (a multiple of 512), one format and one activation.
// switched: the op switch first (always, on this driver). The cores only count rounds, so the
// jobs' rounds follow each other, two in flight; the jobs go by m, the largest first.
func GenDQSeq(s *npuseq.Seq, switched bool, jobs []DQJob, Din uint32, format, act int) error {
	r := DQRun{Restore: true, Stages: []DQStage{{Y: 0, X: 1, W: 2, Din: Din, Fmt: format, Act: act, Jobs: jobs}}}
	if switched {
		r.Switch = SwitchFLM
	}
	return GenDQRun(s, &r)
}

// GenDQRun writes run r's sequence into s: GenDQSeq's for one stage, and for more each next
// stage's in-features, units and activation written to the cores once the stage before is out
// (the kernel reads them within every call), the mem tiles put on its rows and y.
func GenDQRun(s *npuseq.Seq, r *DQRun) error {
	type plan struct {
		order  []int
		geo    []dqGeometry
		groups []uint32
	}
	if len(r.Stages) == 0 {
		return fmt.Errorf("flmdec: a run of no stages")
	}
	plans := make([]plan, len(r.Stages))
	calls := uint32(0)
	for si := range r.Stages {
		st := &r.Stages[si]
		glu := st.Act == ActGLU
		passCols := uint32(512)
		if glu {
			passCols = 256
		}
		if st.Din%dqKTile != 0 || st.Din == 0 || len(st.Jobs) == 0 || st.Y > 4 || st.X > 4 || st.W > 4 {
			return fmt.Errorf("flmdec: a product of %d in-features, or no jobs", st.Din)
		}
		p := &plans[si]
		p.order = make([]int, len(st.Jobs))
		p.geo = make([]dqGeometry, len(st.Jobs))
		p.groups = make([]uint32, len(st.Jobs))
		for k := range st.Jobs {
			j := &st.Jobs[k]
			if j.W.Fmt != st.Fmt || j.Rows == 0 {
				return fmt.Errorf("flmdec: a job of another format, or empty")
			}
			p.groups[k] = j.Groups
			if p.groups[k] == 0 {
				p.groups[k] = j.W.groups(glu)
			}
			if p.groups[k] == 0 || j.YPitch < (p.groups[k]+7)/8*passCols {
				return fmt.Errorf("flmdec: a job's y pitch %d for %d groups", j.YPitch, p.groups[k])
			}
			p.order[k] = k
			p.geo[k] = dqGeo(j.Rows)
			calls += p.geo[k].blocks * ((p.groups[k] + 7) / 8)
		}
		slices.SortStableFunc(p.order, func(a, b int) int { return int(p.geo[b].m) - int(p.geo[a].m) })
	}

	s.Reset()
	sw := uint32(0)
	switch r.Switch {
	case SwitchFLM:
		s.Raw(dqSwitch.words, dqSwitch.n)
		sw = 1
	case SwitchBlocks:
		s.Raw(dqSwitchBlocks.words, dqSwitchBlocks.n)
		sw = 1
	}
	// a round's y rows are written once the round after it is issued: at most two in flight, a BD
	// set (round % 2) used again only once its round is out
	round, outstanding := 0, 0
	waitRound := func() {
		for r := uint32(0); r < 4; r++ {
			s.Wait(npuseq.Tile{Col: r}, npuseq.S2MM, 0)
			s.Wait(npuseq.Tile{Col: r + 4}, npuseq.S2MM, 0)
		}
		outstanding--
	}
	rtp := func(word, v uint32) {
		for r := 0; r < dqRows; r++ {
			for c := 0; c < dqCols; c++ {
				s.Write32(coreTile(r, c), dqRTPAddr+4*word, v)
			}
		}
	}
	curM, curGLU := uint32(128), false // the mem tiles' rows and y: the switch's
	for si := range r.Stages {
		st, p := &r.Stages[si], &plans[si]
		glu := st.Act == ActGLU
		passCols := uint32(512)
		if glu {
			passCols = 256
		}
		halfCols := passCols / 2
		kDivK := st.Din / dqKTile
		m0 := p.geo[p.order[0]].m
		if si == 0 {
			if glu {
				rearm(s, m0, rtmGLU)
			} else if m0 != 128 {
				rearm(s, m0, rtmPlain)
			}
			// each core's RTP block, then go
			for r := 0; r < dqRows; r++ {
				for c := 0; c < dqCols; c++ {
					t := coreTile(r, c)
					s.Write32(t, dqRTPAddr+4*dqRTPKDivK, kDivK)
					s.Write32(t, dqRTPAddr+4*dqRTPM, m0/16)
					s.Write32(t, dqRTPAddr+4*dqRTPAct, uint32(st.Act))
					s.Write32(t, dqRTPAddr+4*dqRTPFmt, uint32(st.Fmt))
					s.Write32(t, dqRTPAddr+4*dqRTPOp, dqOp)
					s.Write32(t, dqRTPAddr+4*dqRTPCalls, calls)
					s.Write32(t, dqRTPAddr+4*dqRTPSw, sw)
				}
			}
			for r := 0; r < dqRows; r++ {
				for c := 0; c < dqCols; c++ {
					s.Write32(coreTile(r, c), dqOpLock, 1)
				}
			}
		} else {
			// the stage before out: every core waits for its next call's first weights, and reads
			// these within it
			for outstanding > 0 {
				waitRound()
			}
			prev := &r.Stages[si-1]
			if kDivK != prev.Din/dqKTile {
				rtp(dqRTPKDivK, kDivK)
			}
			if m0 != curM {
				rtp(dqRTPM, m0/16)
			}
			if st.Act != prev.Act {
				rtp(dqRTPAct, uint32(st.Act))
			}
			if st.Fmt != prev.Fmt {
				rtp(dqRTPFmt, uint32(st.Fmt))
			}
			switch {
			case glu && (!curGLU || m0 != curM):
				rearm(s, m0, rtmGLU)
			case !glu && curGLU:
				rearm(s, m0, rtmRst)
			case !glu && m0 != curM:
				rearm(s, m0, rtmPlain)
			}
		}
		curM, curGLU = m0, glu
		for _, k := range p.order {
			job := &st.Jobs[k]
			m := p.geo[k].m
			if m != curM {
				for outstanding > 0 {
					waitRound()
				}
				rtp(dqRTPM, m/16)
				if glu {
					rearm(s, m, rtmGLU)
				} else {
					rearm(s, m, rtmPlain)
				}
				curM = m
			}
			passes := (p.groups[k] + 7) / 8
			// Q4_K groups in whole passes: a block's passes one task a channel, repeated
			reps := uint32(1)
			if job.W.Fmt == FmtQ4K && p.groups[k]%8 == 0 && passes < 64 {
				reps = passes
			}
			for i := uint32(0); i < p.geo[k].blocks; i++ {
				for j := uint32(0); j < passes; j, round = j+reps, round+1 {
					bd := uint32(round%2) * 8
					row := job.Row + i*m*4
					yOff := uint32(job.YOff) + row*job.YPitch + j*passCols
					xOff := uint32(job.XOff) + row*st.Din
					for col := uint32(0); col < 4; col++ {
						for h := uint32(0); h < 2; h++ {
							c := col + 4*h
							q := 8*j + c
							if q >= p.groups[k] {
								q = 0
							}
							ds, err := job.W.wGroup(q, glu)
							if err != nil {
								return err
							}
							if reps > 1 {
								if job.W.GateUp {
									ds[0].size[0], ds[0].stride[0] = reps, 128*Unit // the next half's
								} else if err := wRepeat(&ds[0], reps, 8*job.W.GUnits*Unit); err != nil {
									return err
								}
							}
							wbd := [2][2]uint32{{2 + bd, 5 + bd}, {4 + bd, 6 + bd}}
							for t, d := range ds {
								s.Memcpy(1, st.W, npuseq.MM2S, npuseq.Tile{Col: c}, wbd[h][t], 1,
									[4]uint32{0, 0, 0, uint32(d.off)}, d.size, d.stride, -1, 0, false, npuseq.AggressiveCache, 15, true)
							}
							ybd := [2]uint32{0 + bd, 3 + bd}
							s.Memcpy(2, st.Y, npuseq.S2MM, npuseq.Tile{Col: c}, ybd[h], 0,
								[4]uint32{0, 0, 0, yOff + col*m*job.YPitch + h*halfCols},
								[4]uint32{reps, 1, m, halfCols}, [4]uint32{passCols, 0, job.YPitch, 1}, -1, 0, true, npuseq.NormalCache, 15, true)
						}
						s.Memcpy(2, st.X, npuseq.MM2S, npuseq.Tile{Col: 2 * col}, 1+bd, 0,
							[4]uint32{0, 0, 0, xOff + col*m*st.Din},
							[4]uint32{reps, kDivK, m, dqKTile}, [4]uint32{0, dqKTile, st.Din, 1}, -1, 0, false, npuseq.NormalCache, 15, true)
					}
					outstanding++
					if outstanding == 2 {
						waitRound()
					}
				}
			}
		}
	}
	for outstanding > 0 {
		waitRound()
	}
	// the switch's configuration left behind
	if r.Restore {
		if curGLU {
			rearm(s, 128, rtmRst)
		} else if curM != 128 {
			rearm(s, 128, rtmPlain)
		}
	}
	return nil
}
