package mxfp4

import (
	"strconv"
	"sync"
	"sync/atomic"
)

// SME (Apple's M4 and later) multiplies on the matrix unit (the one Accelerate reached as AMX
// on the M1 to M3) through ZA's tiles. Run takes it for the jobs with many vectors (the rows of a
// prompt that chose an expert) when BONSAIAI_DEV=mxfp4.sme=N or SetSME asks: the rows 32 at a
// time decoded to float32 in the order of k (row-major in k: a k's 32 rows side by side), the
// vectors 32 at a time the same way, and the products of 32 rows by 32 vectors summed by FMOPA in
// ZA's four float32 tiles (smeTileKernel). The values are Run's but for the order of the float32
// sums: the NEON kernels sum a block's products in int32 first.

// smeTile is the rows and the vectors of a tile: 2 × 16 (the 512-bit streaming vectors of the
// M4: 16 float32) each way, ZA's four float32 tiles.
const smeTile = 32

// smeMin is the vectors from which Run takes a job to SME; 0: never.
var smeMin atomic.Int64

func init() {
	if v, ok := Opt("sme"); ok {
		n, err := strconv.Atoi(v)
		if err != nil {
			n = 1 // mxfp4.sme with no number: every job of more than one vector
		}
		smeMin.Store(int64(max(n, 0)))
	}
}

// HaveSME is whether the CPU has SME with 512-bit streaming vectors (the kernel's tiles).
func HaveSME() bool { return haveSME }

// SetSME makes Run take the jobs of minVecs vectors or more to SME (0: none) where the CPU has
// it, and returns the setting before (for benchmarks comparing the two).
func SetSME(minVecs int) int { return int(smeMin.Swap(int64(max(minVecs, 0)))) }

// smeKernel is the tile's products: out[r*smeTile+v] = Σ_k a[k*smeTile+r] * b[k*smeTile+v].
type smeKernel func(a, b []float32, k int, out *[smeTile * smeTile]float32)

// smeTileGo is smeTileKernel without SME (for the tests of the packing on any CPU).
func smeTileGo(a, b []float32, k int, out *[smeTile * smeTile]float32) {
	clear(out[:])
	for i := range k {
		ar, br := a[i*smeTile:(i+1)*smeTile], b[i*smeTile:(i+1)*smeTile]
		for r, x := range ar {
			o := out[r*smeTile : (r+1)*smeTile]
			for v, y := range br {
				o[v] += x * y
			}
		}
	}
}

// smePanels are the float32 buffers of a tile's rows, reused over the Runs.
var smePanels sync.Pool

// splitSME runs on SME, with kern, the jobs of at least minVecs vectors and returns the others.
func splitSME(jobs []Job, minVecs int, kern smeKernel) []Job {
	var take, rest []Job
	for _, jb := range jobs {
		if len(jb.V) >= minVecs && len(jb.V) > 0 && jb.Rows() > 0 && len(jb.E) > 0 {
			take = append(take, jb)
		} else {
			rest = append(rest, jb)
		}
	}
	if len(take) > 0 {
		runSME(take, kern)
	}
	return rest
}

// runSME runs the jobs on kern over the cores.
func runSME(jobs []Job, kern smeKernel) {
	// the vectors by groups of smeTile: [k][smeTile] of q·s in the rows' order of values (a
	// Vec has a block's even values, then its odd ones), zeros past the last vector
	type group struct{ job, g int }
	var groups []group
	packs := make([][][]float32, len(jobs))
	for j, jb := range jobs {
		packs[j] = make([][]float32, (len(jb.V)+smeTile-1)/smeTile)
		for g := range packs[j] {
			groups = append(groups, group{j, g})
		}
	}
	Parallel(len(groups), func(i int) {
		jb, g := jobs[groups[i].job], groups[i].g
		n := len(jb.V[0].Q)
		p := make([]float32, n*smeTile)
		for v := range min(smeTile, len(jb.V)-g*smeTile) {
			vec := jb.V[g*smeTile+v]
			for b, s := range vec.S {
				q, o := vec.Q[b*Block:(b+1)*Block], b*Block*smeTile+v
				for j := range Block / 2 {
					p[o+2*j*smeTile] = float32(q[j]) * s
					p[o+(2*j+1)*smeTile] = float32(q[Block/2+j]) * s
				}
			}
		}
		packs[groups[i].job][g] = p
	})
	type span struct{ job, lo int }
	var spans []span
	for j, jb := range jobs {
		for lo := 0; lo < jb.Rows(); lo += smeTile {
			spans = append(spans, span{j, lo})
		}
	}
	Parallel(len(spans), func(i int) {
		jb, lo := jobs[spans[i].job], spans[i].lo
		rows := jb.Rows()
		nb := len(jb.E) / rows
		k := nb * Block
		buf, _ := smePanels.Get().(*[]float32)
		if buf == nil || cap(*buf) < k*smeTile {
			s := make([]float32, k*smeTile)
			buf = &s
		}
		a := (*buf)[:k*smeTile]
		n := min(smeTile, rows-lo)
		packRows(a, jb.W[lo*nb*16:(lo+n)*nb*16], jb.E[lo*nb:(lo+n)*nb], nb, n)
		var tile [smeTile * smeTile]float32
		for g, b := range packs[spans[i].job] {
			kern(a, b, k, &tile)
			for v := range min(smeTile, len(jb.V)-g*smeTile) {
				out := jb.Out[g*smeTile+v][lo : lo+n]
				for r := range out {
					out[r] = tile[r*smeTile+v]
				}
			}
		}
		smePanels.Put(buf)
	})
}

// packRows writes n rows' values (blocks w, scales e, nb blocks a row) into a as [k][smeTile],
// zeros for the rows past n.
// A block of the 32 rows at a time: its 4 KiB of a stay in the core's cache (a row at a time
// over all of a, 368 KiB at gpt-oss's 2880, took 2.2 times as long on an M3).
func packRows(a []float32, w, e []byte, nb, n int) {
	for b := range nb {
		out := a[b*Block*smeTile : (b+1)*Block*smeTile]
		for r := range smeTile {
			if r >= n {
				for o := r; o < len(out); o += smeTile {
					out[o] = 0
				}
				continue
			}
			s := scale(e[r*nb+b])
			blk := w[(r*nb+b)*16 : (r*nb+b+1)*16]
			for j, by := range blk {
				out[2*j*smeTile+r] = Values[by&15] * s
				out[(2*j+1)*smeTile+r] = Values[by>>4] * s
			}
		}
	}
}
