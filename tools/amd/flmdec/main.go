// Command flmdec drives AMD FastFlowLM's Qwen4 decode overlay (flm-dev-kit/FLM_Xclbin/Qwen4/
// decode_layer, MIT, built with its pinned toolchain) through bonsaiai, without XRT: the stream
// tests of its host/host.cpp, as a first step of running Qwen4's decode on it.
//
//	go run ./tools/amd/flmdec -xclbin decode.xclbin sink [channels] [units] [tasks] [iters]
//	go run ./tools/amd/flmdec -xclbin decode.xclbin gemv8 [channels] [groups] [nc] [nb] [tasks] [iters]
package main

import (
	"context"
	"encoding/binary"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

const (
	unit  = 4736 // bytes: a stream unit (a Q4_K block of 32 x 256)
	xOff  = 128  // bytes: x's place in a header unit
	yUnit = 96   // floats: a y unit
)

func main() {
	xclbin := flag.String("xclbin", os.ExpandEnv("$HOME/flm/FastFlowLM/flm-dev-kit/FLM_Xclbin/Qwen4/decode_layer/build/xclbins/decode.xclbin"), "the overlay")
	flag.Parse()
	mode := flag.Arg(0)
	arg := func(i, d int) int {
		if flag.NArg() > i {
			v, err := strconv.Atoi(flag.Arg(i))
			if err != nil {
				log.Fatal(err)
			}
			return v
		}
		return d
	}
	ctx := context.Background()
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	kr, err := dev.Kernel()
	if err != nil {
		log.Fatal(err)
	}
	prog, err := kr.Load(ctx, bonsaiai.ProgramSource{Path: *xclbin})
	if err != nil {
		log.Fatal(err)
	}
	defer prog.Close()
	names := prog.Kernels()
	if len(names) != 1 {
		log.Fatalf("kernels %v", names)
	}
	k, err := prog.Kernel(names[0])
	if err != nil {
		log.Fatal(err)
	}

	if mode == "dense" {
		denseTest(ctx, dev, k, arg(1, 2048), arg(2, 4096), arg(3, 1) == 1, arg(4, 0), arg(5, 0), arg(6, 20))
		return
	}
	C := arg(1, 16)
	var G, nc, nb, n, T, iters, xUnits, taskUnits, yUnits int
	switch mode {
	case "sink":
		n, T, iters = arg(2, 2000), arg(3, 1), arg(4, 20)
		xUnits, taskUnits, yUnits = 1, 1+n, 1
	case "gemv8":
		G, nc, nb, T, iters = arg(2, 4), arg(3, 8), arg(4, 4), arg(5, 1), arg(6, 20)
		xUnits = (xOff + nc*512 + unit - 1) / unit
		taskUnits, yUnits = xUnits+G*nc*nb, G
	default:
		log.Fatalf("modes: sink gemv8 dense")
	}
	chBytes := T * taskUnits * unit
	in, err := dev.AllocBuffer(chBytes * C)
	if err != nil {
		log.Fatal(err)
	}
	out, err := dev.AllocBuffer(C * T * yUnits * yUnit * 4)
	if err != nil {
		log.Fatal(err)
	}
	r := rand.New(rand.NewPCG(1, 2))
	b := in.Bytes()
	for c := 0; c < C; c++ {
		for t := 0; t < T; t++ {
			p := b[c*chBytes+t*taskUnits*unit:]
			clear(p[:xUnits*unit])
			h := func(i int, v uint32) { binary.LittleEndian.PutUint32(p[4*i:], v) }
			if mode == "sink" {
				h(0, 1)
				h(1, uint32(n))
				for i := 1; i <= n; i++ {
					p[i*unit] = byte(i + c)
				}
				continue
			}
			h(0, 8)
			h(1, uint32(G))
			h(2, uint32(nc))
			h(3, uint32(nb))
			for i := 0; i < nc*256; i++ {
				binary.LittleEndian.PutUint16(p[xOff+2*i:], uint16(math.Float32bits(float32(r.NormFloat64()))>>16))
			}
			w := p[xUnits*unit : taskUnits*unit]
			for i := range w {
				w[i] = byte(r.IntN(256))
			}
			for blk := 0; blk < G*nc*nb; blk++ { // small finite scales: d bf16 [g 8][row 16] at the unit's start
				for i := 0; i < 128; i++ {
					binary.LittleEndian.PutUint16(w[blk*unit+2*i:], 0x3c00)
				}
			}
		}
	}
	in.SyncToDevice(0, in.Size())
	ob := out.Bytes()
	for i := 0; i+4 <= len(ob); i += 4 {
		binary.LittleEndian.PutUint32(ob[i:], math.Float32bits(-1))
	}
	out.SyncToDevice(0, out.Size())

	var s npuseq.Seq
	it := func(col int) npuseq.Tile { return npuseq.Tile{Col: uint32(col)} }
	for c := 0; c < C; c++ {
		col, row := c%8, uint32(c/8)
		s.Memcpy(4, 1, npuseq.S2MM, it(col), 2+row, row, [4]uint32{0, 0, 0, uint32(c * T * yUnits * yUnit)},
			[4]uint32{1, 1, 1, uint32(T * yUnits * yUnit)}, [4]uint32{0, 0, 0, 1}, -1, 0, false, npuseq.NormalCache, 15, true)
		s.Memcpy(1, 0, npuseq.MM2S, it(col), row, row, [4]uint32{0, 0, 0, uint32(c * chBytes)},
			[4]uint32{1, 1, 1, uint32(chBytes)}, [4]uint32{0, 0, 0, 1}, -1, 0, false, npuseq.NormalCache, 15, true)
	}
	for c := 0; c < C; c++ {
		s.Wait(it(c%8), npuseq.S2MM, uint32(c/8))
	}
	words := s.Words()
	instr, err := dev.AllocBuffer(4*len(words), bonsaiai.WithBufferKind(bonsaiai.BufferInstructions))
	if err != nil {
		log.Fatal(err)
	}
	for i, w := range words {
		binary.LittleEndian.PutUint32(instr.Bytes()[4*i:], w)
	}
	instr.SyncToDevice(0, instr.Size())
	run, err := k.NewRun()
	if err != nil {
		log.Fatal(err)
	}
	run.SetUint64(0, 3).SetBuffer(1, instr).SetUint32(2, uint32(len(words))).SetBuffer(3, in).SetBuffer(4, out)
	if err := run.Err(); err != nil {
		log.Fatal(err)
	}
	if err := run.Run(ctx); err != nil {
		log.Fatal(err)
	}
	t0 := time.Now()
	for i := 0; i < iters; i++ {
		if err := run.Run(ctx); err != nil {
			log.Fatal(err)
		}
	}
	us := float64(time.Since(t0).Microseconds()) / float64(max(iters, 1))
	bytes := float64(chBytes * C)
	fmt.Printf("%s C=%d task_units=%d T=%d: %.1f us/run, %.2f GB/s (%.2f GB/s per channel)\n", mode, C, taskUnits, T, us,
		bytes/us/1e3, bytes/us/1e3/float64(C))
	out.SyncFromDevice(0, out.Size())
	if mode == "sink" {
		ok := true
		for c := 0; c < C; c++ {
			for t := 0; t < T; t++ {
				y := ob[((c*T+t)*yUnit)*4:]
				got, sum := int32(binary.LittleEndian.Uint32(y)), binary.LittleEndian.Uint32(y[4:])
				var want uint32
				for i := 1; i <= n; i++ {
					want += uint32(byte(i + c))
				}
				if got != int32(n) || sum != want {
					ok = false
					fmt.Printf("ch %d task %d: %d %d (want %d %d)\n", c, t, got, sum, n, want)
				}
			}
		}
		fmt.Println("sink check", map[bool]string{true: "OK", false: "FAIL"}[ok])
		return
	}
	fmt.Printf("y[0..3] %v\n", []float32{f32(ob, 0), f32(ob, 1), f32(ob, 2), f32(ob, 3)})
}

func f32(b []byte, i int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])) }

// denseTest runs an N x K q8 product (random weights, iron_q4.quantize8's blocks) as one round
// of the overlay and compares it with float64 on the host. dsLog2 < 0 scales the weights by
// 2^dsLog2 as the mHC down rounds do.
func denseTest(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, N, K int, pk bool, force, dsLog2, iters int) {
	r, err := flmdec.Plan(N, K, 0, force, pk)
	if err != nil {
		log.Fatal(err)
	}
	rnd := rand.New(rand.NewPCG(5, 6))
	w := make([]float32, N*K)
	for i := range w {
		w[i] = float32(rnd.NormFloat64() * 0.02)
	}
	q := flmdec.QuantizeQ8(w, N, K)
	wd := flmdec.DequantQ8(q, N, K)
	ds := float32(math.Ldexp(1, dsLog2))
	x := make([]float32, K)
	for i := range x {
		x[i] = float32(math.Float32frombits(math.Float32bits(float32(rnd.NormFloat64())) & 0xffff0000))
	}
	wbuf, err := dev.AllocBuffer(r.Bytes() + flmdec.PkSlack)
	if err != nil {
		log.Fatal(err)
	}
	if err := r.Pack(wbuf.Bytes(), flmdec.Part{Q: q, N: N, DS: ds}); err != nil {
		log.Fatal(err)
	}
	wbuf.SyncToDevice(0, wbuf.Size())
	hdr, yOff := 0, (r.S*r.XU*flmdec.Unit+4095)/4096*4096
	io, err := dev.AllocBuffer(yOff + flmdec.Channels*r.G*flmdec.YUnit*4)
	if err != nil {
		log.Fatal(err)
	}
	r.WriteHeaders(io.Bytes(), hdr, x)
	io.SyncToDevice(0, io.Size())
	var s npuseq.Seq
	r.Seq(&s, hdr, yOff)
	words := s.Words()
	instr, err := dev.AllocBuffer(4*len(words), bonsaiai.WithBufferKind(bonsaiai.BufferInstructions))
	if err != nil {
		log.Fatal(err)
	}
	for i, v := range words {
		binary.LittleEndian.PutUint32(instr.Bytes()[4*i:], v)
	}
	instr.SyncToDevice(0, instr.Size())
	run, err := k.NewRun()
	if err != nil {
		log.Fatal(err)
	}
	run.SetUint64(0, 3).SetBuffer(1, instr).SetUint32(2, uint32(len(words))).SetBuffer(3, io).SetBuffer(4, wbuf)
	if err := run.Run(ctx); err != nil {
		log.Fatal(err)
	}
	t0 := time.Now()
	for i := 0; i < iters; i++ {
		if err := run.Run(ctx); err != nil {
			log.Fatal(err)
		}
	}
	us := float64(time.Since(t0).Microseconds()) / float64(max(iters, 1))
	io.SyncFromDevice(0, io.Size())
	y := make([]float32, N)
	r.Gather(io.Bytes(), yOff, r.G, y)
	var e2, r2, worst, top float64
	for n := 0; n < N; n++ {
		var ref float64
		for kk := 0; kk < K; kk++ {
			ref += float64(wd[n*K+kk]*ds) * float64(x[kk])
		}
		d := float64(y[n]) - ref
		e2 += d * d
		r2 += ref * ref
		worst = math.Max(worst, math.Abs(d))
		top = math.Max(top, math.Abs(ref))
	}
	fmt.Printf("dense %d x %d (S %d nc %d nb %d G %d packed %v): %.1f us/run, %.2f GB/s, rel rms err %.2e, worst %.2e of %.3f\n",
		N, K, r.S, r.NC, r.NB, r.G, pk, us, float64(N*K*17/16)/us/1e3, math.Sqrt(e2/r2), worst, top)
}
