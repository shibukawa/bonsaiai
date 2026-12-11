package flmdec

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// The DFlash2 drafter of Qwen3.5-4B (vllm/Qwen3.5-4B-DFlash2, Apache-2.0: a 5-layer Qwen3 block drafter
// with grouped dynamic convolutions around its attention and MLP, over the target's taps, the outputs
// of its layers 1, 9, 16, 23 and 28), as AMD FastFlowLM's engine runs it on the verify overlay's draft
// app (its dev kit's FLM_DLL/detail/qwen3_5vl_npu/speculate/dflash2_draft.cpp, MIT): the matrix
// products on the cores (q4_k as OP_PROJ8, the convolutions' kernel projections in bfp16 as
// OP_GEMMB), the attention over the context in a ring of 2048 positions on the cores (keys and values
// in bfp16, OP_ATTN), the block's own 8 keys, the norms, the convolutions and the candidate selector on
// the host. A draft is 8 rows, the anchor (the next token) and 7 mask tokens; its 7 drafts are the
// selector's greedy walk over the top 16 of each row's logits on the draft vocabulary.

const (
	dfD, dfH, dfKVH, dfHD = 2560, 16, 4, 256
	dfNL, dfFF, dfG       = 5, 9216, 16
	dfQD, dfKVD           = dfH * dfHD, dfKVH * dfHD
	dfNG                  = dfD / dfG
	dfRank, dfTopK        = 256, 16
	dfNTap, dfBlock       = 5, 8
	dfEps                 = 1e-6
	dfTheta               = 10000.0
	dfScale               = 0.0625 // 1/sqrt(256)
	dfMask                = 248077
)

// dfTapLayers are the target's layers whose outputs the drafter reads.
var dfTapLayers = [dfNTap]int{1, 9, 16, 23, 28}

type dfLayer struct {
	inNorm, postNorm, qNorm, kNorm []float32
	aBase, mBase                   []float32 // [side 2][tap 2][D]
}

type dfIDs struct {
	qkv, o, gu, down, adyn, mdyn [dfNL]int
	fc, kv, voc                  int
}

// f35Drafter is the drafter on the verify overlay's kernel.
type f35Drafter struct {
	g        dfGeo
	id       dfIDs
	lay      [dfNL]dfLayer
	hidNorm  []float32
	norm     []float32
	selProj  []float32 // [rank][D]
	pred     []byte    // bf16 [vocab][rank]
	succ     []byte
	vids     []int32
	maskEmb  []float32
	embed    []byte // the target's token embeddings (bf16 rows)
	f        *safetensors.File
	k        *bonsaiai.Kernel
	dev      *bonsaiai.Device
	wt, io   *bonsaiai.Buffer
	awt, aio *bonsaiai.Buffer
	runs     []*bonsaiai.Run // a matrix's
	instrs   map[string]*dfInstr
	attnRuns map[[5]int]*bonsaiai.Run
	bufs     []*bonsaiai.Buffer
	vm       []float32 // [layer][slot][KVD]: the values, for re-encoding groups of 8 slots
	dirty    []bool    // [layer][kv 8][unit]
	gdirty   []bool    // [layer][slot/8]
	filled   int
	base     int
	ropePos  [16]int
	ropeCS   [16][dfHD]float32
	Prof     DraftProf
	xs       []uint16
	yf       []float32
}

type dfInstr struct {
	b *bonsaiai.Buffer
	n int
}

// DraftProf is where the drafts' time went.
type DraftProf struct {
	Drafts, Extended, Runs int
	Draft, Extend, NPU     time.Duration
}

func (d *f35Drafter) close() {
	for _, r := range d.runs {
		if r != nil {
			r.Close()
		}
	}
	for _, r := range d.attnRuns {
		r.Close()
	}
	for _, b := range d.bufs {
		b.Close()
	}
	if d.f != nil {
		d.f.Close()
	}
}

func bf16Floats(b []byte) []float32 {
	out := make([]float32, len(b)/2)
	for i := range out {
		out[i] = bf16Float(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return out
}

// openDrafter reads the drafter in dir on the host: its config.json, its tensors (the export's
// DraftHostFile, else the release's model.safetensors), its draft vocabulary (the export's
// DraftVocabFile, else the one bonsaiai holds for Qwen3.5's tokenizer), the target's token
// embeddings embed (bf16 rows of vocab), and the matrices' geometry.
func openDrafter(dir string, embed []byte, vocab int) (*f35Drafter, error) {
	var cfg struct {
		Aux  []int `json:"aux_hidden_state_layer_ids"`
		Mask int   `json:"mask_token_id"`
		TL   struct {
			Hidden int `json:"hidden_size"`
			Layers int `json:"num_hidden_layers"`
			HD     int `json:"head_dim"`
			KVH    int `json:"num_key_value_heads"`
			Inter  int `json:"intermediate_size"`
		} `json:"transformer_layer_config"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, err
	}
	if fmt.Sprint(cfg.Aux) != "[2 10 17 24 29]" || cfg.TL.Hidden != dfD || cfg.TL.Layers != dfNL || cfg.TL.HD != dfHD || cfg.TL.KVH != dfKVH || cfg.TL.Inter != dfFF || cfg.Mask != dfMask {
		return nil, errors.New("flmdec: not Qwen3.5-4B's DFlash2 drafter")
	}
	vb := qwen35DraftVocab
	if b, err := os.ReadFile(filepath.Join(dir, DraftVocabFile)); err == nil {
		vb = b
	}
	vids, err := DecodeDraftVocab(vb)
	if err != nil {
		return nil, err
	}
	if len(vids) == 0 || len(vids)%32 != 0 || vids[len(vids)-1] >= int32(vocab) {
		return nil, fmt.Errorf("flmdec: the draft vocabulary: %d ids (a multiple of 32 within the vocabulary)", len(vids))
	}
	if len(embed) < vocab*2*dfD || vocab <= dfMask {
		return nil, errors.New("flmdec: the drafter's target is not Qwen3.5-4B's vocabulary")
	}
	path := filepath.Join(dir, DraftHostFile)
	if _, err := os.Stat(path); err != nil {
		path = filepath.Join(dir, "model.safetensors")
	}
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, err
	}
	if err := f.MapFile(); err != nil {
		f.Close()
		return nil, err
	}
	d := &f35Drafter{f: f, vids: vids, instrs: map[string]*dfInstr{}, attnRuns: map[[5]int]*bonsaiai.Run{}}
	fail := func(err error) (*f35Drafter, error) {
		d.close()
		return nil, err
	}
	get := func(name string, n int) ([]float32, error) {
		v, err := f.Float32(name)
		if err == nil && len(v) != n {
			err = fmt.Errorf("flmdec: drafter %s: %d values, not %d", name, len(v), n)
		}
		return v, err
	}
	for l := 0; l < dfNL; l++ {
		p := fmt.Sprintf("layers.%d.", l)
		ly := &d.lay[l]
		for _, t := range []struct {
			dst  *[]float32
			name string
			n    int
		}{{&ly.inNorm, "input_layernorm.weight", dfD}, {&ly.postNorm, "post_attention_layernorm.weight", dfD},
			{&ly.qNorm, "self_attn.q_norm.weight", dfHD}, {&ly.kNorm, "self_attn.k_norm.weight", dfHD},
			{&ly.aBase, "attention_conv.base_kernel", 4 * dfD}, {&ly.mBase, "mlp_conv.base_kernel", 4 * dfD}} {
			if *t.dst, err = get(p+t.name, t.n); err != nil {
				return fail(err)
			}
		}
	}
	if d.hidNorm, err = get("hidden_norm.weight", dfD); err != nil {
		return fail(err)
	}
	if d.norm, err = get("norm.weight", dfD); err != nil {
		return fail(err)
	}
	if d.selProj, err = get("candidate_selector.hidden_projection.weight", dfRank*dfD); err != nil {
		return fail(err)
	}
	for _, b := range []struct {
		dst  *[]byte
		name string
	}{{&d.pred, "candidate_selector.predecessor_codebook"}, {&d.succ, "candidate_selector.successor_codebook"}} {
		if *b.dst, err = f.Map(b.name); err != nil {
			return fail(err)
		}
		if len(*b.dst) != vocab*dfRank*2 {
			return fail(fmt.Errorf("flmdec: drafter %s is not (%d, %d) bf16", b.name, vocab, dfRank))
		}
	}
	d.embed = embed
	d.maskEmb = bf16Floats(embed[dfMask*2*dfD : (dfMask+1)*2*dfD])
	// the matrices in set_backend's order
	for l := 0; l < dfNL; l++ {
		d.id.qkv[l] = d.g.add(dfQD+2*dfKVD, dfD, true)
		d.id.o[l] = d.g.add(dfD, dfQD, true)
		d.id.gu[l] = d.g.add(2*dfFF, dfD, true)
		d.id.down[l] = d.g.add(dfD, dfFF, true)
		d.id.adyn[l] = d.g.add(640, dfD, false)
		d.id.mdyn[l] = d.g.add(640, dfD, false)
	}
	d.id.fc = d.g.add(dfD, dfNTap*dfD, true)
	d.id.kv = d.g.add(2*dfNL*dfKVD, dfD, true)
	d.id.voc = d.g.add(len(vids), dfD, true)
	d.g.commit()
	return d, nil
}

// loadDrafter loads the drafter in dir (openDrafter's: an export's draft directory, or a release
// of vllm/Qwen3.5-4B-DFlash2, whose device image is then made and cached there) onto kernel k (the
// verify overlay's).
func (m *F35) loadDrafter(k *bonsaiai.Kernel, dir string) (*f35Drafter, error) {
	d, err := openDrafter(dir, m.embed, m.C.VocabSize)
	if err != nil {
		return nil, err
	}
	d.k, d.dev = k, m.dev
	fail := func(err error) (*f35Drafter, error) {
		d.close()
		return nil, err
	}
	alloc := func(n int) (*bonsaiai.Buffer, error) {
		b, err := m.dev.AllocBuffer(n)
		if err == nil {
			d.bufs = append(d.bufs, b)
		}
		return b, err
	}
	if d.wt, err = alloc(d.g.wtBytes); err != nil {
		return fail(err)
	}
	img := filepath.Join(dir, DraftImageFile)
	if _, err := os.Stat(img); err != nil { // a release: its image made once, beside it
		h := crc32.NewIEEE()
		binary.Write(h, binary.LittleEndian, d.vids)
		img = filepath.Join(dir, fmt.Sprintf("flm-draft-%08x.bin", h.Sum32()))
	}
	if err := image(d.wt, img, d.weights); err != nil {
		return fail(err)
	}
	if d.io, err = alloc(d.g.xBase + max(d.g.xBytes, 4096)); err != nil {
		return fail(err)
	}
	if d.awt, err = alloc(dfNL * dfALU * dfUnit); err != nil {
		return fail(err)
	}
	clear(d.awt.Bytes())
	if err := d.awt.SyncToDevice(0, d.awt.Size()); err != nil {
		return fail(err)
	}
	if d.aio, err = alloc(dfNCh * dfAYU * dfYU * 4); err != nil {
		return fail(err)
	}
	d.vm = make([]float32, dfNL*dfARing*dfKVD)
	d.dirty = make([]bool, dfNL*8*dfAKU)
	d.gdirty = make([]bool, dfNL*dfARing/8)
	for i := range d.ropePos {
		d.ropePos[i] = -1
	}
	// a run a matrix (the weights bound at its offset), the instructions shared by shape
	for _, mx := range d.g.m {
		var q npuseq.Seq
		if mx.q4k {
			genDraftQ4K(&q, &d.g, mx)
		} else {
			genDraftGEMMB(&q, &d.g, mx)
		}
		in, err := d.instr(&q)
		if err != nil {
			return fail(err)
		}
		r, err := k.NewRun()
		if err != nil {
			return fail(err)
		}
		d.runs = append(d.runs, r)
		r.SetUint64(0, 3).SetBuffer(1, in.b).SetUint32(2, uint32(in.n)).SetBuffer(3, d.io).SetBufferAt(4, d.wt, mx.off, d.wt.Size()-mx.off)
		if err := r.Err(); err != nil {
			return fail(err)
		}
	}
	return d, nil
}

// instr is an instruction buffer of q's words, one for each distinct sequence.
func (d *f35Drafter) instr(q *npuseq.Seq) (*dfInstr, error) {
	w := q.Words()
	key := string(unsafe.Slice((*byte)(unsafe.Pointer(&w[0])), 4*len(w)))
	if in, ok := d.instrs[key]; ok {
		return in, nil
	}
	b, n, err := instrBuffer(d.dev, q)
	if err != nil {
		return nil, err
	}
	d.bufs = append(d.bufs, b)
	in := &dfInstr{b, n}
	d.instrs[key] = in
	return in, nil
}

// weights writes the drafter's device image: each matrix's channels' units (commit's layout).
func (d *f35Drafter) weights(b []byte) error {
	f := d.f
	get := func(name string) ([]float32, error) { return f.Float32(name) }
	// a matrix's rows: the parts' float rows one after the other
	type part struct {
		w []float32
		n int
	}
	q4 := func(id int, parts []part) {
		mx := d.g.m[id]
		K, bpr := mx.K, mx.K/256
		rb := mx.N / 32
		nat := make([]byte, rb*bpr*dfUnit)
		var rows [][]float32 // a row block's 32 rows' start, per part
		for _, p := range parts {
			for r := 0; r < p.n/32; r++ {
				rows = append(rows, p.w[r*32*K:])
			}
		}
		parallel(rb, func(i int) {
			for c := 0; c < bpr; c++ {
				f35Chunk4(nat[(i*bpr+c)*dfUnit:], rows[i][c*256:], K)
			}
		})
		parallel(dfNCh, func(c int) {
			sl := mx.cs[c]
			cb0, ncb := mx.k0[sl]/256, mx.kc[sl]/256
			o := mx.off + mx.woff[c]
			for g := mx.g0[c]; g < mx.g0[c]+mx.ng[c]; g++ {
				for cb := 0; cb < ncb; cb++ {
					for bb := 0; bb < 3; bb++ {
						if r := 3*g + bb; r < rb {
							q4kToNPU(b[o:o+dfUnit], nat[(r*bpr+cb0+cb)*dfUnit:])
						}
						o += dfUnit
					}
				}
			}
		})
	}
	gemmb := func(id int, w []float32) {
		mx := d.g.m[id]
		blk := toBlocks(w) // [N][K/8][9]
		kb := mx.K / 8
		parallel(dfNCh, func(c int) {
			ch := b[mx.off+c*mx.chBytes:]
			for sl := 0; sl < mx.nsl; sl++ {
				sp := ch[sl*(mx.hdr+mx.npc*mx.ncb)*dfUnit:]
				putI32s(sp, dfGEMMB, int32(mx.npc), int32(mx.ncb), 1)
				u := sp[mx.hdr*dfUnit:]
				for g := 0; g < mx.npc; g++ {
					for cb := 0; cb < mx.ncb; cb++ {
						for kt := 0; kt < 32; kt++ {
							for half := 0; half < 2; half++ {
								for r8 := 0; r8 < 8; r8++ {
									row := (c*mx.npc+g)*16 + half*8 + r8
									if row < mx.N {
										s := (row*kb + sl*mx.ks/8 + cb*32 + kt) * 9
										copy(u[kt*144+half*72+r8*9:kt*144+half*72+r8*9+9], blk[s:s+9])
									}
								}
							}
						}
						u = u[dfUnit:]
					}
				}
			}
		})
	}
	var kv []part
	for l := 0; l < dfNL; l++ {
		p := fmt.Sprintf("layers.%d.", l)
		var ws [7][]float32
		for i, n := range []string{"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
			"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"} {
			var err error
			if ws[i], err = get(p + n); err != nil {
				return err
			}
		}
		q4(d.id.qkv[l], []part{{ws[0], dfQD}, {ws[1], dfKVD}, {ws[2], dfKVD}})
		q4(d.id.o[l], []part{{ws[3], dfD}})
		q4(d.id.gu[l], []part{{ws[4], dfFF}, {ws[5], dfFF}})
		q4(d.id.down[l], []part{{ws[6], dfD}})
		kv = append(kv, part{ws[1], dfKVD}, part{ws[2], dfKVD})
		for _, c := range []struct {
			id   int
			name string
		}{{d.id.adyn[l], "attention_conv.kernel_projection.weight"}, {d.id.mdyn[l], "mlp_conv.kernel_projection.weight"}} {
			w, err := get(p + c.name)
			if err != nil {
				return err
			}
			gemmb(c.id, w)
		}
	}
	fc, err := get("fc.weight")
	if err != nil {
		return err
	}
	q4(d.id.fc, []part{{fc, dfD}})
	q4(d.id.kv, kv)
	voc := make([]float32, len(d.vids)*dfD)
	for i, id := range d.vids {
		copy(voc[i*dfD:], bf16Floats(d.embed[int(id)*2*dfD:(int(id)+1)*2*dfD]))
	}
	q4(d.id.voc, []part{{voc, len(d.vids)}})
	return nil
}

// putX writes T rows of x (ld floats apart, from column k0, kc columns) as the tasks' x: [64-column
// chunk][row 8][64] bf16, the rows past T zero.
func putX(dst []byte, X []float32, T, ld, k0, kc int) {
	x := unsafe.Slice((*uint16)(unsafe.Pointer(&dst[0])), kc*8)
	for j := 0; j < kc/64; j++ {
		for t := 0; t < 8; t++ {
			o := (j*8 + t) * 64
			if t >= T {
				clear(x[o : o+64])
				continue
			}
			src := X[t*ld+k0+64*j : t*ld+k0+64*j+64]
			for i, v := range src {
				x[o+i] = bf16(v)
			}
		}
	}
}

// mm is Y[t][0..N) = W X[t] for T rows (X rows of K floats, Y rows ldy apart) of matrix id: run and
// run_q4k.
func (d *f35Drafter) mm(ctx context.Context, id int, X []float32, T int, Y []float32, ldy int) error {
	mx := d.g.m[id]
	io := d.io.Bytes()
	if mx.q4k {
		for _, v := range mx.xv {
			sl, kc, k0 := v[0], mx.kc[v[0]], mx.k0[v[0]]
			at := io[d.g.xBase+v[2]:]
			clear(at[:dfXOff])
			putI32s(at, dfProj8, int32(v[1]), int32(kc/256), 1)
			_ = sl
			putX(at[dfXOff:], X, T, mx.K, k0, kc)
			if err := d.io.SyncToDevice(d.g.xBase+v[2], dfXOff+kc*16); err != nil {
				return err
			}
		}
	} else {
		at := io[d.g.xBase:]
		clear(at[:dfXOff])
		putI32s(at, dfGEMMB, int32(mx.npc), int32(mx.ncb), 1)
		putX(at[dfXOff:], X, T, mx.K, 0, mx.ks)
		if err := d.io.SyncToDevice(d.g.xBase, dfXOff+mx.ks*16); err != nil {
			return err
		}
	}
	t0 := time.Now()
	if err := d.runs[id].Run(ctx); err != nil {
		return fmt.Errorf("flmdec: drafter matrix %d: %w", id, err)
	}
	d.Prof.NPU += time.Since(t0)
	d.Prof.Runs++
	ny := mx.yUnits * dfYU * dfNCh
	if err := d.io.SyncFromDevice(0, 4*ny); err != nil {
		return err
	}
	y := unsafe.Slice((*float32)(unsafe.Pointer(&io[0])), ny)
	if mx.q4k {
		for t := 0; t < T; t++ {
			for c := 0; c < dfNCh; c++ {
				for j := 0; j < mx.ng[c]; j++ {
					row0 := 96 * (mx.g0[c] + j)
					n := min(96, mx.N-row0)
					u := y[(c*mx.yUnits+j*8+t)*dfYU:]
					yo := Y[t*ldy+row0 : t*ldy+row0+n]
					if mx.cs[c] == 0 {
						copy(yo, u[:n])
					} else {
						for i := range yo {
							yo[i] += u[i]
						}
					}
				}
			}
		}
		return nil
	}
	for t := 0; t < T; t++ {
		clear(Y[t*ldy : t*ldy+mx.N])
	}
	for c := 0; c < dfNCh; c++ {
		for sl := 0; sl < mx.nsl; sl++ {
			for g := 0; g < mx.npc; g++ {
				for half := 0; half < 2; half++ {
					u := y[(c*mx.yUnits+(sl*mx.npc+g)*2+half)*dfYU:]
					for r := 0; r < 8; r++ {
						row := (c*mx.npc+g)*16 + half*8 + r
						if row >= mx.N {
							continue
						}
						for t := 0; t < T; t++ {
							Y[t*ldy+row] += u[8*r+t]
						}
					}
				}
			}
		}
	}
	return nil
}

// attnStore puts position pos's key (after its norm and rope) and value rows of a layer into the
// ring (slot pos mod 2048): the key's bfp16 rows into its two copies, the value kept for attnFlush.
func (d *f35Drafter) attnStore(layer, pos int, k, v []float32) {
	slot := pos & (dfARing - 1)
	sl, sp := slot/1024, slot%1024
	copy(d.vm[(layer*dfARing+slot)*dfKVD:], v[:dfKVD])
	u1, u2, ri := sp/16, 64+(sp/256)*32+(sp%256)/16, sp%16
	w := d.awt.Bytes()
	for g := 0; g < dfKVH; g++ {
		kv := 2*g + sl
		for kt := 0; kt < 32; kt++ {
			o := kt*144 + (ri/8)*72 + (ri%8)*9
			src := k[g*dfHD+kt*8:]
			enc8(w[dfAKVUnit(layer, kv, u1)*dfUnit+o:], src)
			enc8(w[dfAKVUnit(layer, kv, u2)*dfUnit+o:], src)
		}
		d.dirty[(layer*8+kv)*dfAKU+u1] = true
		d.dirty[(layer*8+kv)*dfAKU+u2] = true
	}
	d.gdirty[layer*(dfARing/8)+slot/8] = true
}

// attnFlush re-encodes the values of every group of 8 slots that changed (V^T units) and sends
// the units that changed.
func (d *f35Drafter) attnFlush() error {
	w := d.awt.Bytes()
	var v8 [8]float32
	for layer := 0; layer < dfNL; layer++ {
		for grp := 0; grp < dfARing/8; grp++ {
			gi := layer*(dfARing/8) + grp
			if !d.gdirty[gi] {
				continue
			}
			d.gdirty[gi] = false
			slot0 := grp * 8
			sl, sp := slot0/1024, slot0%1024
			b, kt := sp/256, (sp%256)/8
			for g := 0; g < dfKVH; g++ {
				kv := 2*g + sl
				for q := 0; q < 16; q++ {
					ui := 64 + b*32 + 16 + q
					un := w[dfAKVUnit(layer, kv, ui)*dfUnit+kt*144:]
					for n := 0; n < 16; n++ {
						for i := 0; i < 8; i++ {
							v8[i] = d.vm[(layer*dfARing+slot0+i)*dfKVD+g*dfHD+16*q+n]
						}
						enc8(un[(n/8)*72+(n%8)*9:], v8[:])
					}
					d.dirty[(layer*8+kv)*dfAKU+ui] = true
				}
			}
		}
		for kv := 0; kv < 8; kv++ {
			base := (layer*8 + kv) * dfAKU
			for u := 0; u < dfAKU; {
				if !d.dirty[base+u] {
					u++
					continue
				}
				e := u
				for e < dfAKU && d.dirty[base+e] {
					d.dirty[base+e] = false
					e++
				}
				if err := d.awt.SyncToDevice(dfAKVUnit(layer, kv, u)*dfUnit, (e-u)*dfUnit); err != nil {
					return err
				}
				u = e
			}
		}
	}
	return nil
}

// attnCtx is attn_ctx: the context part of the attention of the block's rows Q [T][QD] (roped, times
// qscale) over the keys at distance 1 .. min(a - base, 2047 - t) before position a: per row and head
// the max score (log2), the sum of 2^(s - m), and O the unnormalised sum of 2^(s - m) v.
func (d *f35Drafter) attnCtx(ctx context.Context, layer int, Q []float32, T int, qscale float32, a int, m, l, O []float32) error {
	var L [8]int32
	for t := 0; t < T; t++ {
		L[t] = int32(max(0, min(a-d.base, dfARing-1-t)))
	}
	b0, nbk := [2]int{}, [2]int{1, 1}
	{
		n := int(L[0])
		lo, hi := [2]int{1 << 30, 1 << 30}, [2]int{-1, -1}
		s0 := (a - n) & (dfARing - 1)
		for B := 0; B < 8; B++ {
			act := n > 0 && (((256*B-s0)&(dfARing-1)) < n || ((s0-256*B)&(dfARing-1)) < 256)
			if act {
				lo[B/4], hi[B/4] = min(lo[B/4], B%4), max(hi[B/4], B%4)
			}
		}
		for sl := 0; sl < 2; sl++ {
			if hi[sl] >= 0 {
				b0[sl], nbk[sl] = lo[sl], hi[sl]-lo[sl]+1
			}
		}
	}
	w := d.awt.Bytes()
	for c := 0; c < dfNCh; c++ {
		g, pr, sl := c/4, (c/2)%2, c%2
		ch := w[dfAHdrUnit(layer, c)*dfUnit:]
		putI32s(ch, dfAttn, int32(nbk[sl]), int32(sl*1024+256*b0[sl]), int32((a-1)&(dfARing-1)))
		for t := 0; t < 8; t++ {
			putI32s(ch[16+4*t:], L[t])
		}
		xq := unsafe.Slice((*uint16)(unsafe.Pointer(&ch[dfXOff])), 8*8*64)
		for hl := 0; hl < 2; hl++ {
			for kk := 0; kk < 4; kk++ {
				for t := 0; t < 8; t++ {
					dd := xq[((hl*4+kk)*8+t)*64:][:64]
					if t >= T {
						clear(dd)
						continue
					}
					src := Q[t*dfQD+(4*g+2*pr+hl)*dfHD+64*kk:][:64]
					for i, v := range src {
						dd[i] = bf16(v * qscale)
					}
				}
			}
		}
	}
	if err := d.awt.SyncToDevice(dfAHdrUnit(layer, 0)*dfUnit, 16*dfAHdrU*dfUnit); err != nil {
		return err
	}
	key := [5]int{b0[0], nbk[0], b0[1], nbk[1], layer}
	r := d.attnRuns[key]
	if r == nil {
		var q npuseq.Seq
		genDraftAttn(&q, b0, nbk)
		in, err := d.instr(&q)
		if err != nil {
			return err
		}
		if r, err = d.k.NewRun(); err != nil {
			return err
		}
		r.SetUint64(0, 3).SetBuffer(1, in.b).SetUint32(2, uint32(in.n)).SetBuffer(3, d.aio).SetBufferAt(4, d.awt, layer*dfALU*dfUnit, d.awt.Size()-layer*dfALU*dfUnit)
		if err := r.Err(); err != nil {
			r.Close()
			return err
		}
		d.attnRuns[key] = r
	}
	t0 := time.Now()
	if err := r.Run(ctx); err != nil {
		return fmt.Errorf("flmdec: drafter attention: %w", err)
	}
	d.Prof.NPU += time.Since(t0)
	d.Prof.Runs++
	yc := dfAYU * dfYU
	if err := d.aio.SyncFromDevice(0, dfNCh*yc*4); err != nil {
		return err
	}
	y := unsafe.Slice((*float32)(unsafe.Pointer(&d.aio.Bytes()[0])), dfNCh*yc)
	for c0 := 0; c0 < dfNCh; c0 += 2 {
		for hl := 0; hl < 2; hl++ {
			for t := 0; t < T; t++ {
				hh := 4*(c0/4) + 2*((c0/2)%2) + hl
				y0, y1 := y[c0*yc:], y[(c0+1)*yc:]
				m0, l0 := y0[64*dfYU+hl*8+t], y0[64*dfYU+32+hl*8+t]
				m1, l1 := y1[64*dfYU+hl*8+t], y1[64*dfYU+32+hl*8+t]
				o := O[t*dfQD+hh*dfHD:][:dfHD]
				if l0 <= 0 && l1 <= 0 {
					m[t*dfH+hh], l[t*dfH+hh] = -1e30, 0
					clear(o)
					continue
				}
				M := float32(-1e30)
				if l0 > 0 {
					M = m0
				}
				if l1 > 0 {
					M = max(M, m1)
				}
				var w0, w1 float32
				if l0 > 0 {
					w0 = exp2f(m0 - M)
				}
				if l1 > 0 {
					w1 = exp2f(m1 - M)
				}
				m[t*dfH+hh], l[t*dfH+hh] = M, w0*l0+w1*l1
				for n := 0; n < dfHD; n++ {
					q, half, r := n/16, (n%16)/8, n%8
					u := ((hl*16+q)*2+half)*dfYU + 8*r + t
					o[n] = w0*y0[u] + w1*y1[u]
				}
			}
		}
	}
	return nil
}

func exp2f(x float32) float32 { return float32(math.Exp2(float64(x))) }

func dfRMS(y, x, g []float32) {
	inv := float32(1 / math.Sqrt(float64(Dot(x, x)/float32(len(x))+dfEps)))
	for i := range y {
		y[i] = x[i] * inv * g[i]
	}
}

// rope rotates heads (rows of HD in x) to position pos: rotate-half over all 256 dims, theta 10000.
func (d *f35Drafter) rope(x []float32, heads, pos int) {
	s := pos & 15
	cs := &d.ropeCS[s]
	if d.ropePos[s] != pos {
		for i := 0; i < dfHD/2; i++ {
			ang := float64(pos) * math.Pow(dfTheta, -2*float64(i)/dfHD)
			cs[i], cs[dfHD/2+i] = float32(math.Cos(ang)), float32(math.Sin(ang))
		}
		d.ropePos[s] = pos
	}
	for h := 0; h < heads; h++ {
		v := x[h*dfHD : (h+1)*dfHD]
		for i := 0; i < dfHD/2; i++ {
			c, sn := cs[i], cs[dfHD/2+i]
			a, b := v[i], v[i+dfHD/2]
			v[i] = a*c - b*sn
			v[i+dfHD/2] = b*c + a*sn
		}
	}
}

// dfConv is the grouped dynamic convolution: out[l][c] = (base[0][c] + dyn[l][0][c/G]) x[l][c] +
// (base[1][c] + dyn[l][1][c/G]) x[l-1][c], dyn [T][2][NG] at stride ld, x row -1 zero.
func dfConv(x, dyn []float32, ld int, base []float32, T int, out []float32) {
	for l := 0; l < T; l++ {
		dl := dyn[l*ld:]
		for c := 0; c < dfD; c++ {
			g := c / dfG
			s := (base[c] + dl[g]) * x[l*dfD+c]
			if l > 0 {
				s += (base[dfD+c] + dl[dfNG+g]) * x[(l-1)*dfD+c]
			}
			out[l*dfD+c] = s
		}
	}
}

// reset empties the context; restart empties it with the next draft at pos.
func (d *f35Drafter) restart(pos int) {
	d.filled, d.base = max(0, pos), max(0, pos)
	clear(d.vm)
}

// extend reads the taps of positions pos0 .. pos0 + n ([n][5][D] bf16) into the context's keys and
// values (8 rows a run of fc and of the layers' k | v).
func (d *f35Drafter) extend(ctx context.Context, pos0, n int, taps []uint16) error {
	t0 := time.Now()
	defer func() { d.Prof.Extend += time.Since(t0) }()
	if pos0 > d.filled || pos0 < d.base {
		d.base = pos0
	}
	if n > 4096-dfBlock {
		taps = taps[(n-(4096-dfBlock))*dfNTap*dfD:]
		pos0 += n - (4096 - dfBlock)
		n = 4096 - dfBlock
		d.base = pos0
	}
	tf := make([]float32, 8*dfNTap*dfD)
	th := make([]float32, 8*dfD)
	kv := make([]float32, 8*dfNL*2*dfKVD)
	for c0 := 0; c0 < n; c0 += 8 {
		m := min(8, n-c0)
		for i := range tf[:m*dfNTap*dfD] {
			tf[i] = bf16Float(taps[c0*dfNTap*dfD+i])
		}
		if err := d.mm(ctx, d.id.fc, tf, m, th, dfD); err != nil {
			return err
		}
		for t := 0; t < m; t++ {
			dfRMS(th[t*dfD:(t+1)*dfD], th[t*dfD:(t+1)*dfD], d.hidNorm)
		}
		if err := d.mm(ctx, d.id.kv, th, m, kv, dfNL*2*dfKVD); err != nil {
			return err
		}
		for l := 0; l < dfNL; l++ {
			for t := 0; t < m; t++ {
				pos := pos0 + c0 + t
				k := kv[t*dfNL*2*dfKVD+l*2*dfKVD:]
				for h := 0; h < dfKVH; h++ {
					dfRMS(k[h*dfHD:(h+1)*dfHD], k[h*dfHD:(h+1)*dfHD], d.lay[l].kNorm)
				}
				d.rope(k, dfKVH, pos)
				d.attnStore(l, pos, k[:dfKVD], k[dfKVD:2*dfKVD])
			}
		}
	}
	d.Prof.Extended += n
	if err := d.attnFlush(); err != nil {
		return err
	}
	d.filled = pos0 + n
	return nil
}

// draft is the block pass at position a (the context's length) after anchor (its embedding
// anchorEmb): the 7 drafts.
func (d *f35Drafter) draft(ctx context.Context, a int, anchor int32, anchorEmb []float32) ([]int32, error) {
	if a != d.filled {
		return nil, fmt.Errorf("flmdec: a draft at %d of a context of %d", a, d.filled)
	}
	t0 := time.Now()
	defer func() { d.Prof.Draft += time.Since(t0); d.Prof.Drafts++ }()
	const T = dfBlock
	h := make([]float32, T*dfD)
	x := make([]float32, T*dfD)
	xc := make([]float32, T*dfD)
	dyn := make([]float32, T*640)
	qkv := make([]float32, T*(dfQD+2*dfKVD))
	q := make([]float32, T*dfQD)
	kn := make([]float32, T*dfKVD)
	vn := make([]float32, T*dfKVD)
	o := make([]float32, T*dfQD)
	y := make([]float32, T*dfD)
	gu := make([]float32, T*2*dfFF)
	g := make([]float32, T*dfFF)
	cm := make([]float32, T*dfH)
	cl := make([]float32, T*dfH)
	copy(h, anchorEmb)
	for t := 1; t < T; t++ {
		copy(h[t*dfD:], d.maskEmb)
	}
	const qs = dfScale * 1.4426950408889634
	rows := func(f func(t int)) {
		var wg sync.WaitGroup
		for t := 0; t < T; t++ {
			wg.Add(1)
			go func() { defer wg.Done(); f(t) }()
		}
		wg.Wait()
	}
	for li := 0; li < dfNL; li++ {
		L := &d.lay[li]
		for t := 0; t < T; t++ {
			dfRMS(x[t*dfD:(t+1)*dfD], h[t*dfD:(t+1)*dfD], L.inNorm)
		}
		if err := d.mm(ctx, d.id.adyn[li], x, T, dyn, 640); err != nil {
			return nil, err
		}
		dfConv(x, dyn, 640, L.aBase, T, xc)
		if err := d.mm(ctx, d.id.qkv[li], xc, T, qkv, dfQD+2*dfKVD); err != nil {
			return nil, err
		}
		for t := 0; t < T; t++ {
			r := qkv[t*(dfQD+2*dfKVD):]
			copy(q[t*dfQD:(t+1)*dfQD], r[:dfQD])
			copy(kn[t*dfKVD:(t+1)*dfKVD], r[dfQD:dfQD+dfKVD])
			copy(vn[t*dfKVD:(t+1)*dfKVD], r[dfQD+dfKVD:])
			qt := q[t*dfQD : (t+1)*dfQD]
			for hh := 0; hh < dfH; hh++ {
				dfRMS(qt[hh*dfHD:(hh+1)*dfHD], qt[hh*dfHD:(hh+1)*dfHD], L.qNorm)
			}
			d.rope(qt, dfH, a+t)
			kt := kn[t*dfKVD : (t+1)*dfKVD]
			for hh := 0; hh < dfKVH; hh++ {
				dfRMS(kt[hh*dfHD:(hh+1)*dfHD], kt[hh*dfHD:(hh+1)*dfHD], L.kNorm)
			}
			d.rope(kt, dfKVH, a+t)
		}
		if err := d.attnCtx(ctx, li, q, T, qs, a, cm, cl, o); err != nil {
			return nil, err
		}
		// the block's own 8 keys
		rows(func(t int) {
			var sj [T]float32
			for hh := 0; hh < dfH; hh++ {
				kv := hh / (dfH / dfKVH)
				qh := q[t*dfQD+hh*dfHD:][:dfHD]
				M := cm[t*dfH+hh]
				for j := 0; j < T; j++ {
					sj[j] = qs * Dot(qh, kn[j*dfKVD+kv*dfHD:][:dfHD])
					M = max(M, sj[j])
				}
				var wc float32
				if cl[t*dfH+hh] > 0 {
					wc = exp2f(cm[t*dfH+hh] - M)
				}
				sum := wc * cl[t*dfH+hh]
				oh := o[t*dfQD+hh*dfHD:][:dfHD]
				for c := range oh {
					oh[c] *= wc
				}
				for j := 0; j < T; j++ {
					w := exp2f(sj[j] - M)
					sum += w
					vv := vn[j*dfKVD+kv*dfHD:][:dfHD]
					for c := range oh {
						oh[c] += w * vv[c]
					}
				}
				inv := 1 / sum
				for c := range oh {
					oh[c] *= inv
				}
			}
		})
		if err := d.mm(ctx, d.id.o[li], o, T, y, dfD); err != nil {
			return nil, err
		}
		dfConv(y, dyn[2*dfNG:], 640, L.aBase[2*dfD:], T, xc)
		for i := range h {
			h[i] += xc[i]
		}
		for t := 0; t < T; t++ {
			dfRMS(x[t*dfD:(t+1)*dfD], h[t*dfD:(t+1)*dfD], L.postNorm)
		}
		if err := d.mm(ctx, d.id.mdyn[li], x, T, dyn, 640); err != nil {
			return nil, err
		}
		dfConv(x, dyn, 640, L.mBase, T, xc)
		if err := d.mm(ctx, d.id.gu[li], xc, T, gu, 2*dfFF); err != nil {
			return nil, err
		}
		rows(func(t int) {
			gt, ut := gu[t*2*dfFF:][:dfFF], gu[t*2*dfFF+dfFF:][:dfFF]
			ot := g[t*dfFF:][:dfFF]
			for i, v := range gt {
				e := float32(math.Exp(float64(min(-v, 80))))
				ot[i] = v / (1 + e) * ut[i]
			}
		})
		if err := d.mm(ctx, d.id.down[li], g, T, y, dfD); err != nil {
			return nil, err
		}
		dfConv(y, dyn[2*dfNG:], 640, L.mBase[2*dfD:], T, xc)
		for i := range h {
			h[i] += xc[i]
		}
	}
	hn := make([]float32, T*dfD)
	for t := 0; t < T; t++ {
		dfRMS(hn[t*dfD:(t+1)*dfD], h[t*dfD:(t+1)*dfD], d.norm)
	}
	// the selector: rows 1..7's projections, their logits on the draft vocabulary, the top 16 each,
	// the greedy walk
	NV := len(d.vids)
	proj := make([]float32, T*dfRank)
	logits := make([]float32, (T-1)*NV)
	var mmErr error
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		mmErr = d.mm(ctx, d.id.voc, hn[dfD:], T-1, logits, NV)
	}()
	rows(func(t int) {
		if t == 0 {
			return
		}
		for r := 0; r < dfRank; r++ {
			proj[t*dfRank+r] = Dot(hn[t*dfD:(t+1)*dfD], d.selProj[r*dfD:(r+1)*dfD])
		}
	})
	wg.Wait()
	if mmErr != nil {
		return nil, mmErr
	}
	var cid [T - 1][dfTopK]int32
	var cval [T - 1][dfTopK]float32
	rows(func(t int) {
		if t == 0 {
			return
		}
		lg := logits[(t-1)*NV : t*NV]
		ids, vals := &cid[t-1], &cval[t-1]
		for i := 0; i < dfTopK; i++ {
			ids[i], vals[i] = int32(i), lg[i]
		}
		mn := 0
		for i := 1; i < dfTopK; i++ {
			if vals[i] < vals[mn] {
				mn = i
			}
		}
		mnv := vals[mn]
		for v := dfTopK; v < NV; v++ {
			if lg[v] > mnv {
				vals[mn], ids[mn] = lg[v], int32(v)
				mn = 0
				for i := 1; i < dfTopK; i++ {
					if vals[i] < vals[mn] {
						mn = i
					}
				}
				mnv = vals[mn]
			}
		}
		for i := range ids {
			ids[i] = d.vids[ids[i]]
		}
	})
	out := make([]int32, T-1)
	prev := anchor
	var pw [dfRank]float32
	for j := 1; j < T; j++ {
		pp := d.pred[int(prev)*dfRank*2:]
		for r := 0; r < dfRank; r++ {
			pw[r] = bf16Float(binary.LittleEndian.Uint16(pp[2*r:])) * proj[j*dfRank+r]
		}
		best, bv := 0, float32(-1e30)
		for i := 0; i < dfTopK; i++ {
			id := cid[j-1][i]
			sp := d.succ[int(id)*dfRank*2:]
			var c float32
			for r := 0; r < dfRank; r++ {
				c += bf16Float(binary.LittleEndian.Uint16(sp[2*r:])) * pw[r]
			}
			v := cval[j-1][i] + c
			if v > bv || (v == bv && id < cid[j-1][best]) {
				bv, best = v, i
			}
		}
		prev = cid[j-1][best]
		out[j-1] = prev
	}
	return out, nil
}
