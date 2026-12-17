package iron

import (
	"fmt"
	"math"
	"runtime"
	"time"
	"unsafe"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
)

// The decode step's full attention of gpt-oss on the host, the host step "gptoss_attn"
// (tools/amd/iron_gptoss.py's GptOssAttnHost, GPTOSS_HOST_ATTN): the device's command ends after
// the layer's q, k and v (k and v written into the cache's row of the call), the host attends over
// the cache's rows in float32 and writes the heads' outputs, which the next command's o_proj reads,
// and the residual into it. It reads the cache in place, the rows the device wrote since its last
// read made visible (gptossAttnForget pulls that back where a prompt or an import writes rows).

// GptOssAttn is a gptoss_attn host step's shape: Heads query heads over Groups key-value groups of
// Dim; a cache row is Row elements (the groups' keys, then their values); the residual is Hidden
// elements from ResAt of the third read; Sinks a head's learned logit in the softmax.
type GptOssAttn struct {
	Heads  int       `json:"heads"`
	Groups int       `json:"groups"`
	Dim    int       `json:"dim"`
	Row    int       `json:"row"`
	ResAt  int       `json:"res_at"`
	Hidden int       `json:"hidden"`
	Sinks  []float32 `json:"sinks"`
}

func (a *GptOssAttn) check() error {
	switch {
	case a.Heads <= 0 || a.Groups <= 0 || a.Dim <= 0 || a.Heads%a.Groups != 0:
		return fmt.Errorf("%d heads over %d groups of %d", a.Heads, a.Groups, a.Dim)
	case a.Row != 2*a.Groups*a.Dim:
		return fmt.Errorf("a row of %d, not the groups' keys and values (%d)", a.Row, 2*a.Groups*a.Dim)
	case len(a.Sinks) != a.Heads:
		return fmt.Errorf("%d sinks for %d heads", len(a.Sinks), a.Heads)
	}
	return nil
}

// gptossAttnChunk is the keys a task of a group's scores or values takes.
const gptossAttnChunk = 1024

// gptossAttnScratch is the buffers of gptoss_attn steps, reused from call to call.
type gptossAttnScratch struct {
	q      []uint16  // the heads' q times 1/sqrt(Dim), in bf16 (as the device's A phase)
	w      []float32 // the heads' weights, [head][position]
	part   []float32 // the tasks' weighted values, [task][head of the group][Dim]
	mx     []float32 // attendI8's: the tasks' maxima, [task][head of the group]
	sum    []float32 // and their sums at them
	out    []uint16  // the heads' outputs in ya's layout
	synced map[int]int
	// the host's copies of the layers' keys and values (BONSAIAI_DEV=iron.gptoss.kv=bf16|int8|int4:
	// the attention reads them, not the device's cache), [layer] = {keys, values}
	stores map[int]*[2]*qsaStore
	i8     map[int]*gptossStore // iron.gptoss.kv=int8's copies, laid out for the kernels
	prof   [3]time.Duration     // the scores', the softmax's and the values' time, added up
}

// gptossAttnForget says the device's cache rows from from on may be new to the host (a prompt's
// or an import's): the next gptoss_attn steps make them visible again.
// u16bytes is u16's bytes.
func u16bytes(u []uint16) []byte {
	if len(u) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&u[0])), 2*len(u))
}

func (m *Model) gptossAttnForget(from int) {
	if m.attn == nil {
		return
	}
	for l, s := range m.attn.synced {
		m.attn.synced[l] = min(s, max(from, 0))
	}
}

// gptossAttnStep runs a decode step's host step gptoss_attn of layer h.Layer at position: its
// reads q, the cache and the residual's source, its writes the heads' outputs and the residual.
func (m *Model) gptossAttnStep(v *version, h *HostStep, position int) error {
	a := h.GptOssAttn
	// three reads (q, the device's cache, the residual's source), or two where the host alone keeps
	// the keys and values (q, k and v; the residual's source)
	if a == nil || len(h.Reads) < 2 || len(h.Reads) > 3 || len(h.Writes) != 2 {
		return fmt.Errorf("iron: gptoss_attn of layer %d: no shape, or %d reads and %d writes", h.Layer, len(h.Reads), len(h.Writes))
	}
	if err := a.check(); err != nil {
		return fmt.Errorf("iron: gptoss_attn of layer %d: %w", h.Layer, err)
	}
	H, D, R := a.Heads, a.Dim, a.Row
	n := position + 1
	if m.attn == nil {
		m.attn = &gptossAttnScratch{synced: map[int]int{}}
	}
	s := m.attn
	if len(h.Reads) == 2 { // no cache on the device: q, k and v in the first read, the host's copy
		return m.gptossHostAttn(v, h, position)
	}
	q, err := m.viewRegion(v, h.Reads[0], 2*H*D)
	if err != nil {
		return fmt.Errorf("iron: gptoss_attn of layer %d: %w", h.Layer, err)
	}
	cache := h.Reads[1]
	all, err := m.region(v, cache)
	if err != nil {
		return err
	}
	if n*R*2 > len(all) {
		return fmt.Errorf("iron: gptoss_attn of layer %d: position %d past the cache's %d rows", h.Layer, position, len(all)/(2*R))
	}
	// the rows the device wrote since the host last read them (this call's at least)
	from := min(s.synced[h.Layer], position)
	if err := m.buffer(v, cache.Argument).SyncFromDevice(cache.Offset+from*R*2, (n-from)*R*2); err != nil {
		return err
	}
	s.synced[h.Layer] = n
	kv := u16view(all, n*R)
	if f, ok := gptossKVFormat(); ok && f == KVInt8 {
		st := s.storeI8(h.Layer, a)
		if from == 0 || st.n > n {
			st.n = 0
		}
		// the rows the device wrote since: into the host's copy (a prompt's many in parallel)
		p0 := min(from, st.n)
		st.page((n - 1) / gptossPage)
		grain := max(1, (n-p0)/(4*gptossThreads()))
		parallel(gptossThreads(), n-p0, max(grain, 16), func(lo, hi int) {
			tmp := make([]float32, a.Dim)
			for p := p0 + lo; p < p0+hi; p++ {
				row := kv[p*R : p*R+R]
				st.put(p, row[:a.Groups*a.Dim], row[a.Groups*a.Dim:], tmp)
			}
		})
		st.n = n
		s.attendI8(a, u16view(q, H*D), st, n)
	} else if ok {
		st := s.store(h.Layer, f, a)
		tmp := make([]float32, a.Groups*a.Dim)
		for p := from; p < n; p++ { // the rows the device wrote since: into the host's copy
			row := u16bytes(kv[p*R : p*R+R])
			st[0].put(p, row[:2*a.Groups*a.Dim], tmp)
			st[1].put(p, row[2*a.Groups*a.Dim:], tmp)
		}
		s.attendStore(a, u16view(q, H*D), st, n)
	} else {
		s.attend(a, u16view(q, H*D), kv, n)
	}
	if err := m.writeRegion(v, h.Writes[0], u16bytes(s.out)); err != nil {
		return err
	}
	// the residual, for the next command's o_proj
	res, err := m.viewRegion(v, h.Reads[2], 2*(a.ResAt+a.Hidden))
	if err != nil {
		return fmt.Errorf("iron: gptoss_attn of layer %d: %w", h.Layer, err)
	}
	return m.writeRegion(v, h.Writes[1], res[2*a.ResAt:2*(a.ResAt+a.Hidden)])
}

// attend is the attention of q (H x D bf16, before the scale) over the cache's first n rows of
// kv (rows of Row bf16), its heads' outputs into s.out in ya's layout (a group's heads, then as
// much unused). The scores a task a group's chunk of keys (each key row read once for the
// group's heads), the softmax a head (its sink in the maximum and the sum), the weighted values
// a task a group's chunk again. (One pass a chunk with sgemm's products was no faster: its
// packing of 8-row products took more than the products, 2026-12-17.)
func (s *gptossAttnScratch) attend(a *GptOssAttn, qv, kv []uint16, n int) {
	H, G, D, R := a.Heads, a.Groups, a.Dim, a.Row
	HG := H / G
	t0 := time.Now()
	// q times 1/sqrt(D), rounded to bf16 as the device's attention reads it
	s.q = grow(s.q, H*D)
	qf := make([]float32, H*D)
	scale := float32(1 / math.Sqrt(float64(D)))
	for i := range qf {
		qf[i] = math.Float32frombits(uint32(qv[i])<<16) * scale
	}
	flmdec.PackBF16(s.q, qf)
	s.w = grow(s.w, H*n)
	chunks := (n + gptossAttnChunk - 1) / gptossAttnChunk
	threads := runtime.GOMAXPROCS(0)
	parallel(threads, G*chunks, 1, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			g, c := t/chunks, t%chunks
			p0, p1 := c*gptossAttnChunk, min(n, (c+1)*gptossAttnChunk)
			for p := p0; p < p1; p++ {
				k := kv[p*R+g*D : p*R+g*D+D]
				for j := range HG {
					hd := g*HG + j
					s.w[hd*n+p] = flmdec.DotBF16(s.q[hd*D:hd*D+D], k)
				}
			}
		}
	})
	t1 := time.Now()
	sums := make([]float32, H)
	parallel(threads, H, 1, func(lo, hi int) {
		for hd := lo; hd < hi; hd++ {
			w := s.w[hd*n : hd*n+n]
			mx := a.Sinks[hd]
			for _, x := range w {
				mx = max(mx, x)
			}
			for p := range w {
				w[p] = max(w[p]-mx, -80)
			}
			f32.Exp(w, w)
			sum := float32(math.Exp(float64(a.Sinks[hd] - mx)))
			for _, x := range w {
				sum += x
			}
			sums[hd] = sum
		}
	})
	t2 := time.Now()
	s.part = grow(s.part, G*chunks*HG*D)
	clear(s.part)
	parallel(threads, G*chunks, 1, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			g, c := t/chunks, t%chunks
			p0, p1 := c*gptossAttnChunk, min(n, (c+1)*gptossAttnChunk)
			acc := s.part[t*HG*D : (t+1)*HG*D]
			for p := p0; p < p1; p++ {
				val := kv[p*R+G*D+g*D : p*R+G*D+g*D+D]
				for j := range HG {
					// a weight past e^-30 of its head's largest adds nothing a bf16 output keeps
					if w := s.w[(g*HG+j)*n+p]; w >= qsaOneLeast {
						flmdec.AxpyBF16(acc[j*D:j*D+D], w, val)
					}
				}
			}
		}
	})
	t3 := time.Now()
	s.finish(a, sums, chunks)
	s.prof[0] += t1.Sub(t0)
	s.prof[1] += t2.Sub(t1)
	s.prof[2] += t3.Sub(t2)
}

// finish joins the tasks' weighted values into the heads' outputs (by their sums), in ya's
// layout: a group's heads, then as much unused (zeros).
func (s *gptossAttnScratch) finish(a *GptOssAttn, sums []float32, chunks int) {
	G, D := a.Groups, a.Dim
	HG := a.Heads / G
	block := 2 * HG * D
	s.out = grow(s.out, G*block)
	clear(s.out)
	o := make([]float32, D)
	for g := range G {
		for j := range HG {
			hd := g*HG + j
			clear(o)
			for c := range chunks {
				acc := s.part[(g*chunks+c)*HG*D+j*D:]
				for d := range D {
					o[d] += acc[d]
				}
			}
			inv := 1 / sums[hd]
			for d := range o {
				o[d] *= inv
			}
			flmdec.PackBF16(s.out[g*block+j*D:g*block+j*D+D], o)
		}
	}
}

// bf16Round is f rounded to bf16 (to nearest, ties to even), as a float32.
func bf16Round(f float32) float32 {
	b := math.Float32bits(f)
	return math.Float32frombits((b + 0x7fff + (b>>16)&1) &^ 0xffff)
}

// gptossKVFormat is BONSAIAI_DEV=iron.gptoss.kv's format (k8v4: the keys' int8, the values'
// int4, as KVInt4 with gptossK8V4).
// Without it the int8 copy (the AVX-512 kernels'); "device" reads the device's cache in place
// (bf16, the attention a key and a head at a time: ok false).
func gptossKVFormat() (KVFormat, bool) {
	v := devenv.Value("iron.gptoss.kv")
	switch v {
	case "":
		return KVInt8, true
	case "device":
		return KVBF16, false
	}
	if v == "k8v4" {
		return KVInt4, true
	}
	f, err := ParseKVFormat(v)
	return f, err == nil
}

// gptossK8V4 reports whether iron.gptoss.kv asks for int8 keys and int4 values.
func gptossK8V4() bool { return devenv.Value("iron.gptoss.kv") == "k8v4" }

// store is layer's host copies of its keys and values in format f (a scale a head for int8).
func (s *gptossAttnScratch) store(layer int, f KVFormat, a *GptOssAttn) *[2]*qsaStore {
	if s.stores == nil {
		s.stores = map[int]*[2]*qsaStore{}
	}
	st := s.stores[layer]
	if st == nil || st[0].f != f {
		w := a.Groups * a.Dim
		kf := f
		if f == KVInt4 && gptossK8V4() {
			kf = KVInt8
		}
		st = &[2]*qsaStore{newQSAStore(kf, w, a.Dim), newQSAStore(f, w, a.Dim)}
		s.stores[layer] = st
		s.synced[layer] = 0
	}
	return st
}

// attendStore is attend over the host's copies st of the keys and values (rows dequantized to
// float32 a group at a time).
func (s *gptossAttnScratch) attendStore(a *GptOssAttn, qv []uint16, st *[2]*qsaStore, n int) {
	H, G, D := a.Heads, a.Groups, a.Dim
	HG := H / G
	t0 := time.Now()
	qf := make([]float32, H*D)
	scale := float32(1 / math.Sqrt(float64(D)))
	for i := range qf { // times 1/sqrt(D), rounded to bf16 as the device reads it
		b := math.Float32bits(math.Float32frombits(uint32(qv[i])<<16) * scale)
		qf[i] = math.Float32frombits((b + 0x7fff + (b>>16)&1) &^ 0xffff)
	}
	s.w = grow(s.w, H*n)
	chunks := (n + gptossAttnChunk - 1) / gptossAttnChunk
	threads := runtime.GOMAXPROCS(0)
	parallel(threads, G*chunks, 1, func(lo, hi int) {
		k := make([]float32, D)
		for t := lo; t < hi; t++ {
			g, c := t/chunks, t%chunks
			for p := c * gptossAttnChunk; p < min(n, (c+1)*gptossAttnChunk); p++ {
				st[0].getRange(p, g*D, D, k)
				for j := range HG {
					hd := g*HG + j
					q := qf[hd*D : hd*D+D]
					var d0, d1, d2, d3 float32
					for i := 0; i < D; i += 4 {
						d0 += q[i] * k[i]
						d1 += q[i+1] * k[i+1]
						d2 += q[i+2] * k[i+2]
						d3 += q[i+3] * k[i+3]
					}
					s.w[hd*n+p] = d0 + d1 + d2 + d3
				}
			}
		}
	})
	t1 := time.Now()
	sums := make([]float32, H)
	parallel(threads, H, 1, func(lo, hi int) {
		for hd := lo; hd < hi; hd++ {
			w := s.w[hd*n : hd*n+n]
			mx := a.Sinks[hd]
			for _, x := range w {
				mx = max(mx, x)
			}
			for p := range w {
				w[p] = max(w[p]-mx, -80)
			}
			f32.Exp(w, w)
			sum := float32(math.Exp(float64(a.Sinks[hd] - mx)))
			for _, x := range w {
				sum += x
			}
			sums[hd] = sum
		}
	})
	t2 := time.Now()
	s.part = grow(s.part, G*chunks*HG*D)
	clear(s.part)
	parallel(threads, G*chunks, 1, func(lo, hi int) {
		v := make([]float32, D)
		for t := lo; t < hi; t++ {
			g, c := t/chunks, t%chunks
			acc := s.part[t*HG*D : (t+1)*HG*D]
			for p := c * gptossAttnChunk; p < min(n, (c+1)*gptossAttnChunk); p++ {
				st[1].getRange(p, g*D, D, v)
				for j := range HG {
					if w := s.w[(g*HG+j)*n+p]; w >= qsaOneLeast {
						f32.Axpy(acc[j*D:j*D+D], w, v)
					}
				}
			}
		}
	})
	t3 := time.Now()
	s.finish(a, sums, chunks)
	s.prof[0] += t1.Sub(t0)
	s.prof[1] += t2.Sub(t1)
	s.prof[2] += t3.Sub(t2)
}

// storeI8 is layer's int8 copy of its keys and values.
func (s *gptossAttnScratch) storeI8(layer int, a *GptOssAttn) *gptossStore {
	if s.i8 == nil {
		s.i8 = map[int]*gptossStore{}
	}
	st := s.i8[layer]
	if st == nil {
		st = newGptossStore(a.Groups, a.Dim)
		s.i8[layer] = st
	}
	return st
}

// gptossHostAttn is a gptoss_attn step of a layer whose keys and values only the host keeps (an
// export whose full layers keep no cache on the device): its first read the decode step's q, k
// and v (H, then G, then G rows of D, bf16), the call's k and v put into the int8 copy at
// position, the attention over it.
func (m *Model) gptossHostAttn(v *version, h *HostStep, position int) error {
	a := h.GptOssAttn
	H, G, D := a.Heads, a.Groups, a.Dim
	qkv, err := m.viewRegion(v, h.Reads[0], 2*(H+2*G)*D)
	if err != nil {
		return fmt.Errorf("iron: gptoss_attn of layer %d: %w", h.Layer, err)
	}
	s := m.attn
	st := s.storeI8(h.Layer, a)
	u := u16view(qkv, (H+2*G)*D)
	st.put(position, u[H*D:(H+G)*D], u[(H+G)*D:(H+2*G)*D], make([]float32, D))
	st.n = position + 1
	s.attendI8(a, u[:H*D], st, position+1)
	if err := m.writeRegion(v, h.Writes[0], u16bytes(s.out)); err != nil {
		return err
	}
	res, err := m.viewRegion(v, h.Reads[1], 2*(a.ResAt+a.Hidden))
	if err != nil {
		return fmt.Errorf("iron: gptoss_attn of layer %d: %w", h.Layer, err)
	}
	return m.writeRegion(v, h.Writes[1], res[2*a.ResAt:2*(a.ResAt+a.Hidden)])
}

// gptossPromptAttn runs a prompt chunk's host step gptoss_prompt_attn of layer h.Layer: the
// chunk's rows from start (rows of them) put into the layer's copy, each query attending
// over every key up to its own; its write the heads' outputs, a row a query (H x D).
func (m *Model) gptossPromptAttn(v *version, h *HostStep, start, rows int) error {
	a := h.GptOssAttn
	if a == nil || len(h.Reads) != 3 || len(h.Writes) != 1 {
		return fmt.Errorf("iron: gptoss_prompt_attn of layer %d: no shape, or %d reads and %d writes", h.Layer, len(h.Reads), len(h.Writes))
	}
	if err := a.check(); err != nil {
		return fmt.Errorf("iron: gptoss_prompt_attn of layer %d: %w", h.Layer, err)
	}
	H, G, D := a.Heads, a.Groups, a.Dim
	q, err := m.viewRegion(v, h.Reads[0], 2*rows*H*D)
	if err != nil {
		return err
	}
	k, err := m.viewRegion(v, h.Reads[1], 2*rows*G*D)
	if err != nil {
		return err
	}
	vv, err := m.viewRegion(v, h.Reads[2], 2*rows*G*D)
	if err != nil {
		return err
	}
	if m.attn == nil {
		m.attn = &gptossAttnScratch{synced: map[int]int{}}
	}
	s := m.attn
	st := s.storeI8(h.Layer, a)
	ku, vu := u16view(k, rows*G*D), u16view(vv, rows*G*D)
	st.page((start + rows - 1) / gptossPage) // the pages before the rows go in in parallel
	parallel(gptossThreads(), rows, 16, func(lo, hi int) {
		tmp := make([]float32, D)
		for i := lo; i < hi; i++ {
			st.put(start+i, ku[i*G*D:(i+1)*G*D], vu[i*G*D:(i+1)*G*D], tmp)
		}
	})
	st.n = start + rows
	out := make([]uint16, rows*H*D)
	attendChunk(a, u16view(q, rows*H*D), st, start, rows, out)
	return m.writeRegion(v, h.Writes[0], u16bytes(out))
}

// gptossHostLayers are the decode step's gptoss_attn steps of layers whose keys and values the
// host alone keeps (two reads: no cache on the device).
func (m *Model) gptossHostLayers() []*HostStep {
	if m.decode == nil {
		return nil
	}
	var out []*HostStep
	for i := range m.decode.m.Host {
		if h := &m.decode.m.Host[i]; h.Kind == "gptoss_attn" && h.GptOssAttn != nil && len(h.Reads) == 2 {
			out = append(out, h)
		}
	}
	return out
}

// gptossRowBytes is a position's bytes of the host's rows in ExportRows: each such layer's keys,
// then its values (bf16, G x D each).
func (m *Model) gptossRowBytes() int {
	n := 0
	for _, h := range m.gptossHostLayers() {
		n += 2 * 2 * h.GptOssAttn.Groups * h.GptOssAttn.Dim
	}
	return n
}

// gptossExport writes positions [from, to)'s host rows (the int8 copies' values in bf16) at
// offset o of each position's rb bytes of out.
func (m *Model) gptossExport(out []byte, rb, o, from, to int) {
	for _, h := range m.gptossHostLayers() {
		a := h.GptOssAttn
		w := a.Groups * a.Dim
		st := m.attnStore(h.Layer, a)
		for p := from; p < to; p++ {
			row := u16view(out[(p-from)*rb+o:], 2*w)
			st.get(p, row[:w], row[w:])
		}
		o += 4 * w
	}
}

// gptossImport puts n positions from from of rows (ExportRows' layout, the host rows at offset
// o) into the host's copies.
func (m *Model) gptossImport(rows []byte, rb, o, from, n int) {
	for _, h := range m.gptossHostLayers() {
		a := h.GptOssAttn
		w := a.Groups * a.Dim
		st := m.attnStore(h.Layer, a)
		tmp := make([]float32, a.Dim)
		for i := range n {
			row := u16view(rows[i*rb+o:], 2*w)
			st.put(from+i, row[:w], row[w:], tmp)
		}
		st.n = from + n
		o += 4 * w
	}
}

// attnStore is layer's host copy (gptossStore), made where missing.
func (m *Model) attnStore(layer int, a *GptOssAttn) *gptossStore {
	if m.attn == nil {
		m.attn = &gptossAttnScratch{synced: map[int]int{}}
	}
	return m.attn.storeI8(layer, a)
}
