package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec/overlay"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// g4Attn runs the fused prefill overlay's attention column alone, as FastFlowLM's host test does:
// random q, k, v of L positions (heads q heads, nd kv heads; inter: [K | V] rows, else the halves),
// against a softmax over the same values on the CPU.
func g4Attn(ctx context.Context, dev *bonsaiai.Device, full bool, L, heads, nd int, inter, alone bool) {
	kr, err := dev.Kernel()
	if err != nil {
		log.Fatal(err)
	}
	x := overlay.Gemma4Prefill
	if alone {
		x = overlay.Gemma4E4BAttn256
		if full {
			x = overlay.Gemma4E4BAttn512
		}
	}
	p, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: x})
	if err != nil {
		log.Fatal(err)
	}
	defer p.Close()
	k, err := p.Kernel(p.Kernels()[0])
	if err != nil {
		log.Fatal(err)
	}
	c, win := flmdec.G4AttnSWA, 512
	if full {
		c, win = flmdec.G4AttnFull, L
	}
	DH := c.DH
	row := nd * DH
	kvRow, kvGap := row, L*row
	if inter {
		kvRow, kvGap = 2*row, row
	}
	r := rand.New(rand.NewPCG(1, 2))
	qv := make([]float32, L*heads*DH)
	kk := make([]float32, L*row)
	vv := make([]float32, L*row)
	for _, a := range [][]float32{qv, kk, vv} {
		for i := range a {
			a[i] = float32(r.NormFloat64()) * 0.3
		}
	}
	alloc := func(n int) *bonsaiai.Buffer {
		b, err := dev.AllocBuffer(n)
		if err != nil {
			log.Fatal(err)
		}
		return b
	}
	put := func(b []byte, i int, v float32) {
		binary.LittleEndian.PutUint16(b[2*i:], uint16((math.Float32bits(v)+0x7FFF+(math.Float32bits(v)>>16)&1)>>16))
	}
	bq, bo, bkv := alloc(L*heads*DH*2), alloc(L*heads*DH*2), alloc((2*L+256)*row*2)
	for i, v := range qv {
		put(bq.Bytes(), i, v)
	}
	for t := 0; t < L; t++ {
		for j := 0; j < row; j++ {
			put(bkv.Bytes(), t*kvRow+j, kk[t*row+j])
			put(bkv.Bytes(), t*kvRow+kvGap+j, vv[t*row+j])
		}
	}
	bq.SyncToDevice(0, bq.Size())
	bkv.SyncToDevice(0, bkv.Size())
	hs := make([]int, heads)
	for i := range hs {
		hs[i] = i
	}
	grp := heads / nd
	var q npuseq.Seq
	if alone {
		a, w := flmdec.G4Attn256, win
		if full {
			a, w = flmdec.G4Attn512, 0
		}
		flmdec.G4Attn2Seq(&q, a, 0, L, w, heads, grp, kvRow, kvGap)
	} else {
		flmdec.G4AttnSeq(&q, c, 0, L, win, hs, heads, nd, func(h int) int { return h / grp }, kvRow, kvGap)
	}
	if err := q.Err(); err != nil {
		log.Fatal(err)
	}
	w := q.Words()
	ib, err := dev.AllocBuffer(4*len(w), bonsaiai.WithBufferKind(bonsaiai.BufferInstructions))
	if err != nil {
		log.Fatal(err)
	}
	for i, v := range w {
		binary.LittleEndian.PutUint32(ib.Bytes()[4*i:], v)
	}
	ib.SyncToDevice(0, ib.Size())
	run, err := k.NewRun()
	if err != nil {
		log.Fatal(err)
	}
	run.SetUint64(0, 3).SetBuffer(1, ib).SetUint32(2, uint32(len(w))).SetBuffer(3, bo).SetBuffer(4, bq).SetBuffer(5, bkv)
	t0 := time.Now()
	if err := run.Run(ctx); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("attention %v L %d heads %d nd %d inter %v: %v\n", full, L, heads, nd, inter, time.Since(t0))
	bo.SyncFromDevice(0, bo.Size())
	var ab, aa, bb float64
	for t := 0; t < L; t++ {
		for h := 0; h < heads; h++ {
			kvh := h / grp
			qq := qv[(t*heads+h)*DH : (t*heads+h+1)*DH]
			var sc []float64
			mx := math.Inf(-1)
			lo := 0
			if !full {
				lo = max(0, t-win+1)
			}
			for j := lo; j <= t; j++ {
				var d float64
				for e := 0; e < DH; e++ {
					d += float64(qq[e]) * float64(kk[j*row+kvh*DH+e])
				}
				sc = append(sc, d)
				mx = max(mx, d)
			}
			var z float64
			for i := range sc {
				sc[i] = math.Exp(sc[i] - mx)
				z += sc[i]
			}
			for e := 0; e < DH; e++ {
				var o float64
				for i := range sc {
					o += sc[i] / z * float64(vv[(lo+i)*row+kvh*DH+e])
				}
				g := float64(math.Float32frombits(uint32(binary.LittleEndian.Uint16(bo.Bytes()[2*((t*heads+h)*DH+e):])) << 16))
				ab += o * g
				aa += o * o
				bb += g * g
			}
		}
	}
	fmt.Printf("cosine vs CPU %.5f\n", ab/math.Sqrt(aa*bb))
}
