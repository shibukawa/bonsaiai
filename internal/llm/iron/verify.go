package iron

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"syscall"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"

	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// The version checking drafts (tools/amd/iron_verify.py, iron_export_lm.py --verify): a call of
// VerifyRows tokens from start (the next token and the drafts after it) that runs as a prompt
// chunk does, but returns the logits of every row, and runs its linears through the decode
// step's GEMV for all the rows at once. A prompt chunk costs the chunk's time whatever its rows
// (a 2-token call 4 decode steps on Qwen3.5-0.8B); this one costs about a decode step.
//
// The recurrent states (Qwen3.5's Gated DeltaNet) run the decode step's operator a row at a
// time; each layer keeps the state after each row but the last in its "rows_state" buffer, and
// Keep writes back the one after the last row kept.

// rowsState is the suffix of a recurrent layer's buffer of the states after each of a check's
// rows but the last.
const rowsState = ".rows_state"

// VerifyRows is the rows a call checking drafts runs (Verify), 0 for an export without the
// version.
func (m *Model) VerifyRows() int {
	if m.verify == nil || len(m.verify.m.Inputs) == 0 {
		return 0
	}
	return m.verify.m.Inputs[0].Shape[0]
}

// Verify runs ids (VerifyRows of them) from position start and returns the logits after each.
// Every row's keys and values and the recurrent states after the last row are written, as a
// prompt chunk's; Keep then puts back the states after fewer of them. The call must end within
// the prompt chunk it starts in (the recurrent states' slot is the chunk's): start % chunk +
// VerifyRows <= chunk.
func (m *Model) Verify(ctx context.Context, ids []int32, start int) ([][]float32, error) {
	if m.released {
		return nil, errReleased
	}
	v := m.verify
	R := m.VerifyRows()
	if R == 0 {
		return nil, errors.New("iron: the export has no version checking drafts (export it with --verify)")
	}
	if len(ids) != R {
		return nil, fmt.Errorf("iron: %d tokens to check, the version takes %d", len(ids), R)
	}
	C := m.Manifest.Config.PrefillChunk
	if start < 0 || start+R > m.Manifest.Config.MaxSeqLen {
		return nil, fmt.Errorf("iron: %d tokens from %d do not fit the cache of %d", R, start, m.Manifest.Config.MaxSeqLen)
	}
	if len(m.Manifest.Checkpoints) > 0 && start%C+R > C {
		return nil, fmt.Errorf("iron: a check from %d crosses the chunk boundary at %d", start, (start/C+1)*C)
	}
	if !m.verifySlots() {
		if err := m.ringCheck(start); err != nil {
			return nil, err
		}
	}
	own := callValues(ids[R-1], start+R-1, start, R)
	m.ringValues(own, start, start+R-1)
	values, err := m.complete(v, own)
	if err != nil {
		return nil, err
	}
	if m.verifySlots() {
		// the recurrent states read from the spare slots where the last check left them when this
		// one goes on from its rows kept, else (put back first) from their checkpoint slot
		if m.vkept.n == 0 || start != m.vkept.start+m.vkept.n {
			if err := m.flushVerify(); err != nil {
				return nil, err
			}
			if err := m.ringCheck(start); err != nil {
				return nil, err
			}
		}
		c := m.gdnCheckpoint()
		slot := stateSlot(c, start)
		if m.vkept.n > 0 {
			slot = c.Slots - R + m.vkept.n - 1
		}
		values["verify_slot"] = int64(slot)
	}
	for _, in := range v.m.Inputs {
		if in.DType != "int32" {
			return nil, fmt.Errorf("iron: input %s of %s is not token ids", in.Name, in.DType)
		}
		if err := m.writeInput(v, in.Name, int32Bytes(ids)); err != nil {
			return nil, err
		}
	}
	for _, e := range v.m.Encoders {
		if err := m.encode(v, &e, ids, values); err != nil {
			return nil, err
		}
	}
	if err := m.carry(v, values); err != nil {
		return nil, err
	}
	if err := m.fillHostTables(ids); err != nil {
		return nil, err
	}
	if err := m.fillContextRows(ids, start); err != nil {
		return nil, err
	}
	if err := m.runRows(ctx, v, values, "verify"); err != nil {
		return nil, err
	}
	m.ringWrote(start + R - 1) // the n-gram convolution's state (its slot; the GDN's in the spare ones)
	return m.rowLogits(v, R)
}

// runRows runs a version of a few rows (the check of drafts, the MTP layer's) once its inputs are
// written: its runs kept, as the decode step's, when their control code fits the device heap; else
// made for each call.
func (m *Model) runRows(ctx context.Context, v *version, values map[string]int64, name string) error {
	// as before a prompt chunk: an empty command in the decode step's context (chunkBarrier)
	if err := m.chunkBarrier(ctx); err != nil {
		return err
	}
	if err := m.flmToDevice(); err != nil {
		return err
	}
	// The runs kept, as the decode step's, when their control code fits the device heap beside
	// the decode step's (Qwen3.5-0.8B: 26 and 30 MB of ELF, 64 MiB of heap); else made for each
	// call, as a prompt chunk's, the decode step's dropped when even one does not fit.
	if v.runs == nil && !v.perCall {
		for k := range v.m.Kernels {
			run, err := m.newRun(v, k)
			if err != nil {
				v.closeRuns()
				if !heapFull(err) {
					return fmt.Errorf("iron: %s command %d: %w", name, k, err)
				}
				v.perCall = true
				m.logf("%s: its commands do not stay in the device heap beside the decode step's: made for each call", name)
				break
			}
			v.runs = append(v.runs, run)
		}
		if len(v.runs) > 0 {
			v.run = v.runs[0]
		}
	}
	if !v.perCall {
		return m.runCommands(ctx, v, values)
	}
	timing := devenv.On("iron.timing")
	for k := range v.m.Kernels {
		t0 := time.Now()
		run, err := m.newRun(v, k)
		if heapFull(err) {
			// the decode step's runs and the other versions' kept ones (the MTP layer's) out of the
			// heap: each makes them again when it next runs
			m.dropDecode()
			run, err = m.newRun(v, k)
		}
		if err != nil {
			return fmt.Errorf("iron: %s command %d: %w", name, k, err)
		}
		t1 := time.Now()
		err = m.verifyHost(v, k, values)
		if err == nil {
			err = writeWords(run.Scratchpad(), v.m.Kernels[k].Parameters, values)
		}
		if err == nil {
			err = run.Run(ctx)
		}
		t2 := time.Now()
		run.Close()
		if timing {
			fmt.Fprintf(os.Stderr, "%s command %d: setup %.1f ms, run %.1f ms, close %.1f ms\n", name, k,
				t1.Sub(t0).Seconds()*1000, t2.Sub(t1).Seconds()*1000, time.Since(t2).Seconds()*1000)
		}
		if err != nil {
			return fmt.Errorf("iron: %s command %d: %w", name, k, err)
		}
	}
	return nil
}

// verifyHost runs the version's host steps before its command k: moe_route_rows (Qwen4's
// experts, routed on the host for each row: iron_qwen35.SparseMoe.rows_body) and qsa (its
// sparse attention).
func (m *Model) verifyHost(v *version, k int, values map[string]int64) error {
	for i := range v.m.Host {
		h := &v.m.Host[i]
		if h.Command != k {
			continue
		}
		switch h.Kind {
		case "moe_route_rows":
			if err := m.moeRouteRows(v, h, values); err != nil {
				return err
			}
		case "qsa": // the call's rows from start (Qwen4's sparse attention, qsa.go)
			if err := m.qsaStep(v, h, int(values["start"]), int(values["rows"])); err != nil {
				return err
			}
		default:
			return fmt.Errorf("iron: a host step %s before verify command %d", h.Kind, k)
		}
	}
	return nil
}

// moeRouteRows routes each of h.Rows rows of the router's logits as the decode step's MoERoute
// does (the Top largest of the routed experts', softmax over them, the shared expert's sigmoid of
// the logit after them): the experts into values, the weights into h's write.
func (m *Model) moeRouteRows(v *version, h *HostStep, values map[string]int64) error {
	if len(h.Reads) != 1 || len(h.Writes) != 1 || len(h.Reads[0].Shape) != 2 {
		return fmt.Errorf("iron: moe_route_rows of layer %d: %d reads, %d writes", h.Layer, len(h.Reads), len(h.Writes))
	}
	R, L, E, top, wv := h.Rows, h.Reads[0].Shape[1], h.Experts, h.Top, h.WV
	if h.Reads[0].Shape[0] != R || E >= L || wv < top+1 || h.Writes[0].Bytes < 2*R*wv {
		return fmt.Errorf("iron: moe_route_rows of layer %d: %v logits, %d experts, %d weights a row", h.Layer, h.Reads[0].Shape, E, wv)
	}
	logits, err := m.readRegion(v, h.Reads[0], 2*R*L)
	if err != nil {
		return err
	}
	w := make([]byte, 2*R*wv)
	r := newSoftmaxRouter(E, top)
	ids := make([]int32, top)
	var seen map[int]bool
	if path := devenv.Value("iron.union"); path != "" { // the experts of the rows together, into a file
		seen = map[int]bool{}
		defer func() {
			if f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
				fmt.Fprintf(f, "%d %d %d\n", h.Layer, len(seen), R*top)
				f.Close()
			}
		}()
	}
	all := make([]int32, 0, R*top)
	for row := 0; row < R; row++ {
		r.route(logits, row, L)
		for k, e := range r.best {
			if seen != nil {
				seen[e] = true
			}
			putBF16(w, row*wv+k, r.w[k])
			ids[k] = int32(e)
		}
		all = append(all, ids...)
		putBF16(w, row*wv+top, roundBF16(float32(1/(1+math.Exp(-float64(r.vals[E]))))))
		if m.usage != nil {
			m.usage.AddIDs(h.Layer, ids)
		}
	}
	// the experts' places where the layer's tables hold fewer (pool.go: copied in as the decode
	// step's choices are), else the experts themselves
	at := make([]int, 0, len(all))
	if m.pool != nil && h.Layer < len(m.pool.places) {
		var err error
		if at, err = m.placeChoices(h.Layer, all, at); err != nil {
			return err
		}
	} else {
		for _, e := range all {
			at = append(at, int(e))
		}
	}
	for i, p := range at {
		values[fmt.Sprintf("e%d_%d", h.Layer, i)] = int64(p)
	}
	return m.writeRegion(v, h.Writes[0], w)
}

// rowLogits reads the version's logits output of rows rows.
func (m *Model) rowLogits(v *version, rows int) ([][]float32, error) {
	if len(v.m.Outputs) != 1 || v.m.Outputs[0].DType != "bfloat16" {
		return nil, errors.New("iron: the version's output is not bfloat16 logits")
	}
	o := v.m.Outputs[0]
	buf := m.buffer(v, o.Argument)
	if err := buf.SyncFromDevice(o.Offset, o.Bytes); err != nil {
		return nil, err
	}
	per := o.Bytes / 2 / rows
	if p := v.m.LogitParts; p > 0 { // [block][row][2][p]
		if len(m.parts) < o.Bytes/2 {
			m.parts = make([]float32, o.Bytes/2)
		}
		parts := m.parts[:o.Bytes/2]
		vecops.BF16ToF32(parts, buf.Bytes()[o.Offset:o.Offset+o.Bytes])
		n := min(per/2, m.Manifest.Config.VocabSize)
		out := make([][]float32, rows)
		for r := range out {
			out[r] = make([]float32, n)
		}
		for i := 0; i < n; i += p {
			end := min(i+p, n)
			for r := range out {
				base := 2*i*rows + 2*r*p
				row := out[r][i:end]
				copy(row, parts[base:])
				f32.Axpy(row, 1, parts[base+p:base+p+len(row)])
			}
		}
		return out, nil
	}
	n := min(per, m.Manifest.Config.VocabSize)
	out := make([][]float32, rows)
	for r := range out {
		b := buf.Bytes()[o.Offset+2*r*per:]
		row := make([]float32, n)
		for i := range row {
			row[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
		}
		out[r] = row
	}
	return out, nil
}

// Keep makes the recurrent states those after the first kept rows of the check Verify ran
// from start (1 <= kept <= VerifyRows): the states after its last row are written already, so
// kept < VerifyRows copies each layer's state after row kept-1 into the slot the call wrote.
// The keys and values of the rows past kept stay in the caches, unread: the next call writes
// those positions again before it reads them.
func (m *Model) Keep(start, kept int) error {
	if m.released {
		return errReleased
	}
	R := m.VerifyRows()
	if kept < 1 || kept > R {
		return fmt.Errorf("iron: %d rows kept of a check of %d", kept, R)
	}
	if len(m.joins) > 0 {
		for p := start; p < start+kept; p++ {
			m.stepAt(p)
		}
	}
	if m.verifySlots() {
		m.vkept.start, m.vkept.n = start, kept
	}
	if kept == R {
		return nil
	}
	m.ringWrote(start + kept - 1) // the slots now hold the state after the rows kept
	v := m.verify
	spare := m.verifySlots()
	for _, c := range m.Manifest.Checkpoints {
		layer, ok := strings.CutSuffix(c.Buffer, ".state.slots")
		if !ok {
			return fmt.Errorf("iron: recurrent state %s: no rows of a check (only Gated DeltaNet's states)", c.Buffer)
		}
		if win, ok := v.m.Buffers[layer+".window"]; ok {
			// a causal convolution run on the check's rows (iron_verify.causal_conv1d_rows: Qwen4's
			// n-gram layer): its window holds the state before the call, then the rows
			if err := m.keepConv(v, c, layer, win, start, kept, R); err != nil {
				return err
			}
			continue
		}
		if strings.Contains(c.Buffer, ".conv.") {
			continue // a prompt chunk's convolution state (conv_pairs): the check's is in the GDN state
		}
		if spare {
			continue // in the spare slots until another kind of call (flushVerify)
		}
		rp, ok := v.m.Buffers[layer+rowsState]
		if !ok {
			return fmt.Errorf("iron: no buffer %s%s for the recurrent state %s", layer, rowsState, c.Buffer)
		}
		p := m.decode.m.Buffers[c.Buffer]
		size := p.Bytes / c.Slots
		// the states after rows 0 .. R-2 (an older export's), or after every row: row j's at j size
		if rp.Bytes != (R-1)*size && rp.Bytes != R*size {
			return fmt.Errorf("iron: %s%s of %d bytes, %d or %d states of %d", layer, rowsState, rp.Bytes, R-1, R, size)
		}
		src := m.buffer(v, rp.Argument)
		so := rp.Offset + (kept-1)*size
		if err := src.SyncFromDevice(so, size); err != nil {
			return err
		}
		// the slot the call wrote: its last position's (IRON's Checkpoints.at)
		dst := m.buffer(m.decode, p.Argument)
		do := p.Offset + stateSlot(c, start+R)*size
		copy(dst.Bytes()[do:do+size], src.Bytes()[so:so+size])
		if err := dst.SyncToDevice(do, size); err != nil {
			return err
		}
	}
	return nil
}

// keepConv makes the state of a convolution the check ran by iron_verify.causal_conv1d_rows the
// one after its first kept rows: the window is 2 W rows of the channels, the state before the call
// at rows W - (K - 1) .. W, the call's rows after; the state after row kept-1 is the K - 1 rows
// from W - (K - 1) + kept, copied into the slot the call wrote.
func (m *Model) keepConv(v *version, c Checkpoint, layer string, win Placement, start, kept, R int) error {
	p := m.decode.m.Buffers[c.Buffer]
	taps, ok := m.decode.m.Buffers[layer+".taps"]
	if !ok {
		return fmt.Errorf("iron: no buffer %s.taps for the convolution state %s", layer, c.Buffer)
	}
	size := p.Bytes / c.Slots // (K - 1) rows of ch bf16
	chB := taps.Bytes - size  // K rows of taps less K - 1: a row's bytes
	if chB <= 0 || size%chB != 0 || win.Bytes%(2*chB) != 0 {
		return fmt.Errorf("iron: convolution state %s of %d bytes, taps of %d, window of %d", c.Buffer, size, taps.Bytes, win.Bytes)
	}
	k1, W := size/chB, win.Bytes/(2*chB)
	src := m.buffer(v, win.Argument)
	so := win.Offset + (W-k1+kept)*chB
	if err := src.SyncFromDevice(so, size); err != nil {
		return err
	}
	dst := m.buffer(m.decode, p.Argument)
	do := p.Offset + stateSlot(c, start+R)*size
	copy(dst.Bytes()[do:do+size], src.Bytes()[so:so+size])
	return dst.SyncToDevice(do, size)
}

// heapFull says whether making a run failed for want of device heap for its control code:
// ENOSPC, or EAGAIN (amdxdna's CREATE_BO of a control code buffer: "resource temporarily
// unavailable", Qwen4's check of drafts, 62 MB of ELF beside the decode step's 49).
func heapFull(err error) bool {
	return errors.Is(err, syscall.ENOSPC) || errors.Is(err, syscall.EAGAIN)
}

// verifySlots reports whether the check of drafts leaves its rows' recurrent states in spare slots
// after the checkpoints' (tools/amd/iron_qwen35.py's rows_body with iron_verify.ROWS["slots"]),
// read by the next check from the slot its value verify_slot names.
func (m *Model) verifySlots() bool {
	return m.verify != nil && slices.Contains(m.verify.m.Values, "verify_slot")
}

// gdnCheckpoint is a recurrent state with the spare slots (a Gated DeltaNet's): their places are
// those of every such state.
func (m *Model) gdnCheckpoint() Checkpoint {
	for _, c := range m.Manifest.Checkpoints {
		if !strings.Contains(c.Buffer, ".conv.") {
			return c
		}
	}
	return Checkpoint{}
}

// flushVerify puts the recurrent states after the last check's rows kept from the spare slots
// into the checkpoint slot their last position's calls write, before a call of another kind (or
// a check that does not go on from there) reads them.
func (m *Model) flushVerify() error {
	if m.vkept.n == 0 || !m.verifySlots() {
		return nil
	}
	R := m.VerifyRows()
	start, kept := m.vkept.start, m.vkept.n
	m.vkept.n = 0
	m.ringWrote(start + kept - 1)
	for _, c := range m.Manifest.Checkpoints {
		if strings.Contains(c.Buffer, ".conv.") {
			continue
		}
		p, ok := m.decode.m.Buffers[c.Buffer]
		if !ok {
			return fmt.Errorf("iron: no buffer %s of a recurrent state", c.Buffer)
		}
		size := p.Bytes / c.Slots
		buf := m.buffer(m.decode, p.Argument)
		so := p.Offset + (c.Slots-R+kept-1)*size
		do := p.Offset + stateSlot(c, start+kept)*size
		if err := buf.SyncFromDevice(so, size); err != nil {
			return err
		}
		copy(buf.Bytes()[do:do+size], buf.Bytes()[so:so+size])
		if err := buf.SyncToDevice(do, size); err != nil {
			return err
		}
	}
	return nil
}
