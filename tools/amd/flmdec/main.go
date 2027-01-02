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
	"runtime/pprof"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec/overlay"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
	"github.com/shibukawa/bonsaiai/internal/xdna"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

const (
	unit  = 4736 // bytes: a stream unit (a Q4_K block of 32 x 256)
	xOff  = 128  // bytes: x's place in a header unit
	yUnit = 96   // floats: a y unit
)

var ckpt, ngramPath, cacheDir, logitsOut, imatrix *string

func main() {
	ckpt = flag.String("ckpt", os.ExpandEnv("$HOME/models/qwen4src"), "run: the checkpoint")
	ngramPath = flag.String("ngram", os.ExpandEnv("$HOME/models/ngram-real/ngram.safetensors"), "run: the n-gram table")
	cacheDir = flag.String("cache", os.ExpandEnv("$HOME/models/flmdec-cache"), "run: the device images")
	imatrix = flag.String("imatrix", "", "nh: the experts' importance matrix (llama.cpp's imatrix GGUF)")
	logitsOut = flag.String("logits", "", "run: write each step's logits (float32 rows) here")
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
	if mode == "f35qdq" {
		f35QDQ(flag.Arg(1), flag.Arg(2))
		return
	}
	if mode == "g4export" {
		g4Export(flag.Arg(1), flag.Arg(2))
		return
	}
	if mode == "f35export" {
		f35Export(flag.Arg(1), flag.Arg(2))
		return
	}
	if mode == "nhexport" {
		nhExport(flag.Arg(1), flag.Arg(2), flag.Arg(3), arg(4, 32768))
		return
	}
	if mode == "nhcmp" {
		nhCmp(flag.Arg(1), flag.Arg(2), arg(3, 131072))
		return
	}
	if mode == "nhref" {
		nhRefRun(flag.Arg(1), flag.Arg(2), flag.Arg(3), arg(4, 64), flag.Arg(5))
		return
	}
	if mode == "q4kfile" {
		q4kFile(flag.Arg(1), flag.Arg(2), arg(3, 0), arg(4, 0))
		return
	}
	ctx := context.Background()
	// the NPU's lock, as the chat engine takes it for an IRON export: another process's model on
	// the NPU (bonsaiaid's engine) and this tool's runs would take turns, a change of hardware
	// context a command (24 to 33 ms each), and spoil both's times
	if err := llm.LockNPU(ctx); err != nil {
		log.Fatal(err)
	}
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	if mode == "nh" {
		nhRun(ctx, dev, flag.Arg(1), flag.Arg(2), flag.Arg(3), arg(4, 64), flag.Arg(5))
		return
	}
	if mode == "nhsynth" {
		nhSynthRun(ctx, dev, flag.Arg(1), flag.Arg(2), arg(3, 16), arg(4, 4))
		return
	}
	if mode == "nhcheck" {
		nhCheckTest(ctx, dev, flag.Arg(1), flag.Arg(2), flag.Arg(3), arg(4, 512), arg(5, 3))
		return
	}
	if mode == "nhpass" {
		nhPassCost(ctx, dev, flag.Arg(1), flag.Arg(2), flag.Arg(3), arg(4, 512))
		return
	}
	if mode == "nhgen" {
		nhGen(ctx, dev, flag.Arg(1), flag.Arg(2), flag.Arg(3), arg(4, 64))
		return
	}
	if mode == "g4al" {
		g4AL(ctx, dev, flag.Arg(1), flag.Arg(2), arg(3, 150), arg(4, 7))
		return
	}
	if mode == "g4bench" {
		g4Bench(ctx, dev, flag.Arg(1), flag.Arg(2), arg(3, 1024), arg(4, 1024))
		return
	}
	if mode == "g4attn" {
		g4Attn(ctx, dev, flag.Arg(1) == "full", arg(2, 128), arg(3, 8), arg(4, 1), flag.Arg(5) == "inter", flag.Arg(6) == "alone")
		return
	}
	if mode == "g4" {
		g4Run(ctx, dev, flag.Arg(1), flag.Arg(2), *cacheDir, arg(3, 4096), arg(4, 64), arg(5, -1))
		return
	}
	if mode == "rewind" {
		rewind(ctx, dev, flag.Arg(1), flag.Arg(2), arg(3, 700))
		return
	}
	if mode == "pair" {
		pair(ctx, dev, flag.Arg(1), flag.Arg(2), arg(3, 256), arg(4, 16))
		return
	}
	if mode == "swcost" {
		swCost(ctx, dev)
		return
	}
	if mode == "dq" {
		dqTest(ctx, dev, arg(1, 256))
		return
	}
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

	if mode == "prompt" {
		promptTest(ctx, dev, k, flag.Arg(1), arg(2, 256), arg(3, 4))
		return
	}
	if mode == "handoff" {
		handoff(ctx, dev, k, flag.Arg(1), flag.Arg(2), arg(3, 64), arg(4, 256))
		return
	}
	if mode == "stress" {
		stress(ctx, dev, flag.Arg(1), flag.Arg(2), arg(3, 100), arg(4, 500))
		return
	}
	if mode == "promptcmp" {
		promptcmp(ctx, dev, k, flag.Arg(1), flag.Arg(2))
		return
	}
	if mode == "roundtrip" {
		roundtrip(ctx, dev, k, flag.Arg(1), flag.Arg(2))
		return
	}
	if mode == "coexist" {
		coexist(ctx, dev, k, flag.Arg(1), flag.Arg(2))
		return
	}
	if mode == "ppl" {
		pplModel(ctx, dev, k, flag.Arg(1), arg(2, 128))
		return
	}
	if mode == "run" {
		runModel(ctx, dev, k, flag.Arg(1), arg(2, 32))
		return
	}
	if mode == "f35vocab" {
		f35Vocab(flag.Arg(1), flag.Arg(2), flag.Args()[3:])
		return
	}
	if mode == "f35draft" {
		f35Draft(ctx, dev, flag.Arg(1), flag.Arg(2), flag.Arg(3), arg(4, 96))
		return
	}
	if mode == "f35verify" {
		f35Verify(ctx, dev, flag.Arg(1), flag.Arg(2), arg(3, 64))
		return
	}
	if mode == "f35" {
		f35Run(ctx, dev, os.ExpandEnv("$HOME/flm/q35x"), flag.Arg(1), flag.Arg(2), *logitsOut, 248044, arg(3, 256), arg(4, 256))
		return
	}
	if mode == "pst" {
		pstTest(ctx, dev, k, arg(1, 20))
		return
	}
	if mode == "moe" {
		moeTest(ctx, dev, k, arg(1, 20))
		return
	}
	if mode == "hc" {
		hcTest(ctx, dev, k, arg(1, 20))
		return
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

// hcTest runs Qwen4's gated-residual mixer as the engine does (one run, two rounds): v = Wd x / 4
// (256 x 8192), then gate = Wu bf16(silu(v)) (8192 x 256) chained by OP_YX, against float64.
func hcTest(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, iters int) {
	down, err := flmdec.Plan(256, 8192, 0, 0, false)
	if err != nil {
		log.Fatal(err)
	}
	up, err := flmdec.Plan(8192, 256, down.Bytes(), 0, false)
	if err != nil {
		log.Fatal(err)
	}
	rnd := rand.New(rand.NewPCG(7, 8))
	mk := func(n int, sd float64) []float32 {
		w := make([]float32, n)
		for i := range w {
			w[i] = float32(rnd.NormFloat64() * sd)
		}
		return w
	}
	wdq := flmdec.QuantizeQ8(mk(256*8192, 0.02), 256, 8192)
	wuq := flmdec.QuantizeQ8(mk(8192*256, 0.05), 8192, 256)
	wd, wu := flmdec.DequantQ8(wdq, 256, 8192), flmdec.DequantQ8(wuq, 8192, 256)
	x := mk(8192, 1)
	wbuf, err := dev.AllocBuffer(down.Bytes() + up.Bytes() + flmdec.PkSlack)
	if err != nil {
		log.Fatal(err)
	}
	if err := down.Pack(wbuf.Bytes(), flmdec.Part{Q: wdq, N: 256, DS: 0.25}); err != nil {
		log.Fatal(err)
	}
	if err := up.Pack(wbuf.Bytes(), flmdec.Part{Q: wuq, N: 8192}); err != nil {
		log.Fatal(err)
	}
	wbuf.SyncToDevice(0, wbuf.Size())
	yx := (down.YBytes() + flmdec.Unit - 1) / flmdec.Unit
	hdr := 0
	yxHdr := down.S * down.XU * flmdec.Unit
	yh := yxHdr + flmdec.Unit
	yd := yh + yx*flmdec.Unit
	io, err := dev.AllocBuffer(yd + up.YBytes())
	if err != nil {
		log.Fatal(err)
	}
	down.WriteHeaders(io.Bytes(), hdr, x)
	up.WriteYXHeader(io.Bytes(), yxHdr, down, false)
	io.SyncToDevice(0, io.Size())
	var s npuseq.Seq
	down.Seq(&s, hdr, yh)
	up.SeqChained(&s, yxHdr, yh, yx, yd)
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
	gate := make([]float32, 8192)
	up.Gather(io.Bytes(), yd, up.G, gate)
	xb := make([]float64, 8192)
	for i, v := range x {
		xb[i] = float64(roundBF16(v))
	}
	a := make([]float64, 256)
	for n := range a {
		var v float64
		for kk := 0; kk < 8192; kk++ {
			v += float64(wd[n*8192+kk]) * 0.25 * xb[kk]
		}
		a[n] = float64(roundBF16(float32(v / (1 + math.Exp(-v)))))
	}
	var e2, r2, worst, top float64
	for n := 0; n < 8192; n++ {
		var ref float64
		for kk := 0; kk < 256; kk++ {
			ref += float64(wu[n*256+kk]) * a[kk]
		}
		d := float64(gate[n]) - ref
		e2 += d * d
		r2 += ref * ref
		worst = math.Max(worst, math.Abs(d))
		top = math.Max(top, math.Abs(ref))
	}
	fmt.Printf("hc mixer (down 256 x 8192, silu, up 8192 x 256 in one run): %.1f us/run, rel rms err %.2e, worst %.2e of %.3f\n",
		us, math.Sqrt(e2/r2), worst, top)
}

// roundBF16 rounds f to bf16 (to nearest, ties to even).
func roundBF16(f float32) float32 {
	u := math.Float32bits(f)
	u += 0x7fff + (u>>16)&1
	return math.Float32frombits(u &^ 0xffff)
}

// fillQ4K fills Q4_K units (kernel order) as the test host's fill_q4k: random codes, 6-bit
// sub-scales and minimums, S about 2e-4 and M about -1e-3 a row.
func fillQ4K(b []byte, seed uint64) {
	x := seed*0x9E3779B97F4A7C15 + 1
	next := func() uint64 { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x }
	for u := 0; u+flmdec.Unit <= len(b); u += flmdec.Unit {
		blk := b[u : u+flmdec.Unit]
		for i := 0; i < flmdec.Unit; i += 8 {
			binary.LittleEndian.PutUint64(blk[i:], next())
		}
		for i := 0; i < 512; i++ {
			blk[i] &= 63
		}
		for i := 0; i < 32; i++ {
			f := float64(next()>>11) / (1 << 53)
			binary.LittleEndian.PutUint16(blk[4608+2*i:], uint16(math.Float32bits(float32(2e-4*(1+f)))>>16))
			f = float64(next()>>11) / (1 << 53)
			binary.LittleEndian.PutUint16(blk[4672+2*i:], uint16(math.Float32bits(float32(-1e-3*f))>>16))
		}
	}
}

// moeTest runs a layer's MoE (synthetic weights) as one run of the overlay and compares the
// routing and the output with float64 on the host.
func moeTest(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, iters int) {
	shgu, _ := flmdec.Plan(1024, 2048, 0, 0, true)
	shd, _ := flmdec.Plan(2048, 512, shgu.Bytes(), 0, true)
	m := &flmdec.MoE{SHGU: shgu, SHD: shd, RouterOff: shgu.Bytes() + shd.Bytes()}
	rnd := rand.New(rand.NewPCG(9, 10))
	mk := func(n int, sd float64) []float32 {
		w := make([]float32, n)
		for i := range w {
			w[i] = float32(rnd.NormFloat64() * sd)
		}
		return w
	}
	router := mk(flmdec.Experts*flmdec.Hidden, 0.05)
	shq := flmdec.QuantizeQ8(mk(1024*2048, 0.03), 1024, 2048) // gate 512 | up 512
	sdq := flmdec.QuantizeQ8(mk(2048*512, 0.03), 2048, 512)
	x := mk(flmdec.Hidden, 1)
	layer, err := dev.AllocBuffer(m.RouterOff + flmdec.Experts*flmdec.Unit + flmdec.PkSlack)
	if err != nil {
		log.Fatal(err)
	}
	shgu.Pack(layer.Bytes(), flmdec.Part{Q: shq, N: 1024})
	shd.Pack(layer.Bytes(), flmdec.Part{Q: sdq, N: 2048})
	m.WriteRouter(layer.Bytes(), router)
	layer.SyncToDevice(0, layer.Size())
	gu, err := dev.AllocBuffer(flmdec.Experts * 2 * flmdec.GUHalf)
	if err != nil {
		log.Fatal(err)
	}
	dn, err := dev.AllocBuffer(flmdec.Experts * 2 * flmdec.DNHalf)
	if err != nil {
		log.Fatal(err)
	}
	fillQ4K(gu.Bytes(), 1)
	fillQ4K(dn.Bytes(), 2)
	gu.SyncToDevice(0, gu.Size())
	dn.SyncToDevice(0, dn.Size())
	io, err := dev.AllocBuffer(flmdec.IoSize)
	if err != nil {
		log.Fatal(err)
	}
	m.WriteStatic(io.Bytes())
	m.WriteX(io.Bytes(), x)
	io.SyncToDevice(0, io.Size())
	var s npuseq.Seq
	m.Seq(&s)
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
	run.SetUint64(0, 3).SetBuffer(1, instr).SetUint32(2, uint32(len(words))).SetBuffer(3, io).SetBuffer(4, layer).
		SetBuffer(5, gu).SetBuffer(6, dn)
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
	const sg = 0.7
	out := make([]float32, flmdec.Hidden)
	ids, w := m.Result(io.Bytes(), sg, out)

	// the reference: router on x, top 8 renormalized; each expert on bf16(x); the shared expert
	logits := make([]float64, flmdec.Experts)
	for e := range logits {
		for kk, v := range x {
			logits[e] += float64(roundBF16(router[e*flmdec.Hidden+kk])) * float64(v)
		}
	}
	order := make([]int, flmdec.Experts)
	for i := range order {
		order[i] = i
	}
	for i := 0; i < flmdec.Top; i++ {
		for j := i + 1; j < flmdec.Experts; j++ {
			if logits[order[j]] > logits[order[i]] {
				order[i], order[j] = order[j], order[i]
			}
		}
	}
	var sum float64
	rw := make([]float64, flmdec.Top)
	for i := range rw {
		rw[i] = math.Exp(logits[order[i]] - logits[order[0]])
		sum += rw[i]
	}
	idsOK := true
	for i := range rw {
		rw[i] /= sum
		if int(ids[i]) != order[i] {
			idsOK = false
		}
	}
	xb := make([]float64, flmdec.Hidden)
	for i, v := range x {
		xb[i] = float64(roundBF16(v))
	}
	ref := make([]float64, flmdec.Hidden)
	gb, db := gu.Bytes(), dn.Bytes()
	for kk := 0; kk < flmdec.Top; kk++ {
		id := order[kk]
		h := make([]float64, flmdec.Inter)
		for row := 0; row < flmdec.Inter; row++ {
			hh, gg, i := row/256, (row%256)/32, row%32
			var ga, ua float64
			for cb := 0; cb < 8; cb++ {
				g0, u0 := flmdec.GUUnit(id, hh, gg, cb, 0)*flmdec.Unit, flmdec.GUUnit(id, hh, gg, cb, 1)*flmdec.Unit
				for col := 0; col < 256; col++ {
					ga += float64(flmdec.Q4KWeight(gb[g0:], i, col)) * xb[256*cb+col]
					ua += float64(flmdec.Q4KWeight(gb[u0:], i, col)) * xb[256*cb+col]
				}
			}
			h[row] = float64(roundBF16(float32(ga / (1 + math.Exp(-ga)) * ua)))
		}
		for row := 0; row < flmdec.Hidden; row++ {
			hh, rem := row/1024, row%1024
			gg, b, i := rem/64, (rem%64)/32, rem%32
			var y float64
			for cb := 0; cb < 2; cb++ {
				base := ((((id*2+hh)*16+gg)*2+cb)*2 + b) * flmdec.Unit
				for col := 0; col < 256; col++ {
					y += float64(flmdec.Q4KWeight(db[base:], i, col)) * h[256*cb+col]
				}
			}
			ref[row] += rw[kk] * y
		}
	}
	shw, sdw := flmdec.DequantQ8(shq, 1024, 2048), flmdec.DequantQ8(sdq, 2048, 512)
	a := make([]float64, 512)
	for i := range a {
		var g, u float64
		for kk := 0; kk < flmdec.Hidden; kk++ {
			g += float64(shw[i*2048+kk]) * xb[kk]
			u += float64(shw[(512+i)*2048+kk]) * xb[kk]
		}
		a[i] = float64(roundBF16(float32(g / (1 + math.Exp(-g)) * u)))
	}
	shOut := make([]float32, flmdec.Hidden)
	m.SHD.Gather(io.Bytes(), flmdec.IoYD, m.SHD.G, shOut)
	var se2, sr2, xe2, xr2 float64
	for d := 0; d < flmdec.Hidden; d++ {
		var v float64
		for i := 0; i < 512; i++ {
			v += float64(sdw[d*512+i]) * a[i]
		}
		e := float64(shOut[d]) - v
		se2 += e * e
		sr2 += v * v
		ex := float64(out[d]) - sg*float64(shOut[d]) - ref[d]
		xe2 += ex * ex
		xr2 += ref[d] * ref[d]
		ref[d] += sg * v
	}
	fmt.Printf("shared expert rel rms err %.2e, routed experts rel rms err %.2e\n", math.Sqrt(se2/sr2), math.Sqrt(xe2/xr2))
	var e2, r2 float64
	for d := range ref {
		e := float64(out[d]) - ref[d]
		e2 += e * e
		r2 += ref[d] * ref[d]
	}
	fmt.Printf("moe: %.1f us/run; ids %v (ref match %v), weights %.4f.. (ref %.4f..); out rel rms err %.2e\n",
		us, ids, idsOK, w[0], rw[0], math.Sqrt(e2/r2))
}

// pstTest runs a GDN layer's products (hc mixer, in_proj, out_proj, hc mixer, MoE) on the resident
// run, a token at a time, and checks each against float64 (dense) or the per-run result (MoE).
func pstTest(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, tokens int) {
	rnd := rand.New(rand.NewPCG(11, 12))
	mk := func(n int, sd float64) []float32 {
		w := make([]float32, n)
		for i := range w {
			w[i] = float32(rnd.NormFloat64() * sd)
		}
		return w
	}
	// the layer's buffer, as the engine lays it out
	hcd, _ := flmdec.Plan(256, 8192, 0, 0, false)
	hcu, _ := flmdec.Plan(8192, 256, hcd.Bytes(), 0, false)
	shgu, _ := flmdec.Plan(1024, 2048, hcu.WOff+hcu.Bytes(), 0, true)
	shd, _ := flmdec.Plan(2048, 512, shgu.WOff+shgu.Bytes(), 0, true)
	routerOff := shd.WOff + shd.Bytes()
	out, _ := flmdec.Plan(2048, 4096, routerOff+flmdec.Experts*flmdec.Unit, 0, true)
	in, _ := flmdec.Plan(12352, 2048, out.WOff+out.Bytes(), 4, true)
	m := &flmdec.MoE{SHGU: shgu, SHD: shd, RouterOff: routerOff}
	layer, err := dev.AllocBuffer(in.WOff + in.Bytes() + flmdec.PkSlack)
	if err != nil {
		log.Fatal(err)
	}
	lb := layer.Bytes()
	hdq, huq := flmdec.QuantizeQ8(mk(256*8192, 0.02), 256, 8192), flmdec.QuantizeQ8(mk(8192*256, 0.05), 8192, 256)
	inq, outq := flmdec.QuantizeQ8(mk(12352*2048, 0.02), 12352, 2048), flmdec.QuantizeQ8(mk(2048*4096, 0.02), 2048, 4096)
	hcd.Pack(lb, flmdec.Part{Q: hdq, N: 256, DS: 0.25})
	hcu.Pack(lb, flmdec.Part{Q: huq, N: 8192})
	shgu.Pack(lb, flmdec.Part{Q: flmdec.QuantizeQ8(mk(1024*2048, 0.03), 1024, 2048), N: 1024})
	shd.Pack(lb, flmdec.Part{Q: flmdec.QuantizeQ8(mk(2048*512, 0.03), 2048, 512), N: 2048})
	m.WriteRouter(lb, mk(flmdec.Experts*flmdec.Hidden, 0.05))
	out.Pack(lb, flmdec.Part{Q: outq, N: 2048})
	in.Pack(lb, flmdec.Part{Q: inq, N: 12352})
	layer.SyncToDevice(0, layer.Size())
	gu, _ := dev.AllocBuffer(flmdec.Experts * 2 * flmdec.GUHalf)
	dn, _ := dev.AllocBuffer(flmdec.Experts * 2 * flmdec.DNHalf)
	fillQ4K(gu.Bytes(), 1)
	fillQ4K(dn.Bytes(), 2)
	gu.SyncToDevice(0, gu.Size())
	dn.SyncToDevice(0, dn.Size())

	e, err := flmdec.NewEngine(dev, k, 60000)
	if err != nil {
		log.Fatal(err)
	}
	addr, err := e.Capture(ctx, layer, gu, dn)
	if err != nil {
		log.Fatal(err)
	}
	if a, ok := layer.DeviceAddress(); ok {
		fmt.Printf("captured io %x layer %x (bound %x) gu %x dn %x\n", e.DIO(), addr[0], a, addr[1], addr[2])
	}
	io := e.IO.Bytes()
	hcu.WriteYXHeader(io, flmdec.IoUHDR, hcd, false)
	m.SHD.WriteYXHeader(io, flmdec.IoVY, m.SHGU, true)
	xflush := func() {
		xdna.FlushCPU(io[:flmdec.IoRY])
		xdna.FlushCPU(io[flmdec.IoUHDR : flmdec.IoUHDR+flmdec.Unit])
		xdna.FlushCPU(io[flmdec.IoVY : flmdec.IoVY+flmdec.Unit])
	}
	yflush := func(off, n int) { xdna.FlushCPU(io[off : off+n]) }
	hcP := e.HcPhases(hcd, hcu, addr[0])
	inP := e.RoundPhase(in, addr[0], flmdec.IoYD, 0, 0, 0)
	outP := e.RoundPhase(out, addr[0], flmdec.IoYD, 0, 0, 0)
	moeP := e.MoEPhases(m, addr[0], addr[1], addr[2])
	ref := func(q []byte, N, K int, ds float32, x []float32) []float64 {
		w := flmdec.DequantQ8(q, N, K)
		y := make([]float64, N)
		for n := range y {
			for kk := 0; kk < K; kk++ {
				y[n] += float64(w[n*K+kk]*ds) * float64(roundBF16(x[kk]))
			}
		}
		return y
	}
	relErr := func(got []float32, want []float64) float64 {
		var e2, r2 float64
		for i := range want {
			d := float64(got[i]) - want[i]
			e2 += d * d
			r2 += want[i] * want[i]
		}
		return math.Sqrt(e2 / r2)
	}
	var tHC, tIn, tOut, tMoE, tEnd time.Duration
	for t := 0; t < tokens; t++ {
		xn := mk(8192, 1)
		x := mk(2048, 1)
		o := mk(4096, 1)
		t0 := time.Now()
		hcd.WriteHeaders(io, flmdec.IoHDR, xn)
		xflush()
		if err := e.Exec(ctx, hcP...); err != nil {
			log.Fatal(err)
		}
		t1 := time.Now()
		yflush(flmdec.IoYD, hcu.YBytes())
		gate := make([]float32, 8192)
		hcu.Gather(io, flmdec.IoYD, hcu.G, gate)
		in.WriteHeaders(io, flmdec.IoHDR, x)
		xflush()
		if err := e.Exec(ctx, inP); err != nil {
			log.Fatal(err)
		}
		t2 := time.Now()
		yflush(flmdec.IoYD, in.YBytes())
		yin := make([]float32, 12352)
		in.Gather(io, flmdec.IoYD, in.G, yin)
		out.WriteHeaders(io, flmdec.IoHDR, o)
		xflush()
		if err := e.Exec(ctx, outP); err != nil {
			log.Fatal(err)
		}
		t3 := time.Now()
		yflush(flmdec.IoYD, out.YBytes())
		yout := make([]float32, 2048)
		out.Gather(io, flmdec.IoYD, out.G, yout)
		m.WriteX(io, x)
		xflush()
		if err := e.Exec(ctx, moeP...); err != nil {
			log.Fatal(err)
		}
		t4 := time.Now()
		yflush(flmdec.IoTY, 384)
		yflush(flmdec.IoMY, 16*flmdec.MYCU*384)
		mo := make([]float32, 2048)
		ids, _ := m.MoEResult(io, 0.7, mo)
		if err := e.End(ctx); err != nil {
			log.Fatal(err)
		}
		t5 := time.Now()
		tHC += t1.Sub(t0)
		tIn += t2.Sub(t1)
		tOut += t3.Sub(t2)
		tMoE += t4.Sub(t3)
		tEnd += t5.Sub(t4)
		if t == 0 {
			hd := ref(hdq, 256, 8192, 0.25, xn)
			a := make([]float32, 256)
			for i, v := range hd {
				a[i] = roundBF16(float32(v / (1 + math.Exp(-v))))
			}
			fmt.Printf("token 0: hc %.2e, in_proj %.2e, out_proj %.2e, moe ids %v\n", relErr(gate, ref(huq, 8192, 256, 1, a)),
				relErr(yin, ref(inq, 12352, 2048, 1, x)), relErr(yout, ref(outq, 2048, 4096, 1, o)), ids)
		}
	}
	n := time.Duration(tokens)
	fmt.Printf("per token (resident run): hc %v, in_proj %v, out_proj %v, moe %v, end %v\n", tHC/n, tIn/n, tOut/n, tMoE/n, tEnd/n)
}

// runModel runs Qwen4 on the overlay: the prompt (text) a token at a time, then greedy tokens.
func runModel(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, prompt string, gen int) {
	t0 := time.Now()
	m, err := flmdec.Load(ctx, dev, k, *ckpt, *ngramPath, *cacheDir, func(f string, a ...any) { log.Printf(f, a...) })
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("loaded in %.1f s", time.Since(t0).Seconds())
	tok, err := tokenizer.Load(*ckpt + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(prompt)
	var lf *os.File
	if *logitsOut != "" {
		if lf, err = os.Create(*logitsOut); err != nil {
			log.Fatal(err)
		}
		defer lf.Close()
		os.WriteFile(*logitsOut+".ids", []byte(fmt.Sprint(ids)), 0o644)
	}
	var logits []float32
	t1 := time.Now()
	for _, id := range ids {
		if logits, err = m.Step(ctx, id); err != nil {
			log.Fatal(err)
		}
		if lf != nil {
			binary.Write(lf, binary.LittleEndian, logits)
		}
	}
	pt := time.Since(t1)
	var out []int32
	t2 := time.Now()
	for i := 0; i < gen; i++ {
		best := 0
		for j, v := range logits {
			if v > logits[best] {
				best = j
			}
		}
		out = append(out, int32(best))
		if logits, err = m.Step(ctx, int32(best)); err != nil {
			log.Fatal(err)
		}
	}
	gt := time.Since(t2)
	fmt.Printf("time in steps %.1f ms a token, of which waiting for the NPU %.1f ms\n", m.Prof.Step.Seconds()*1000/float64(len(ids)+gen),
		m.Prof.NPU.Seconds()*1000/float64(len(ids)+gen))
	fmt.Printf("prompt %d tokens in %.2f s (%.1f ms a token)\n", len(ids), pt.Seconds(), pt.Seconds()*1000/float64(len(ids)))
	fmt.Printf("generated %d tokens: %.1f ms a token, %.2f tokens/s\n%q\n", gen, gt.Seconds()*1000/float64(gen), float64(gen)/gt.Seconds(),
		tok.Decode(out, false))
}

// pplModel is the perplexity of the first n tokens of a text file, a token at a time.
func pplModel(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, path string, n int) {
	m, err := flmdec.Load(ctx, dev, k, *ckpt, *ngramPath, *cacheDir, nil)
	if err != nil {
		log.Fatal(err)
	}
	tok, err := tokenizer.Load(*ckpt + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))[:n]
	var nll float64
	var top []int
	t0 := time.Now()
	for i := 0; i < n-1; i++ {
		lg, err := m.Step(ctx, ids[i])
		if err != nil {
			log.Fatal(err)
		}
		mx, best := lg[0], 0
		for j, v := range lg {
			if v > mx {
				mx, best = v, j
			}
		}
		var s float64
		for _, v := range lg {
			s += math.Exp(float64(v - mx))
		}
		if from, _ := strconv.Atoi(os.Getenv("PPL_FROM")); i+1 >= from {
			nll += math.Log(s) + float64(mx) - float64(lg[ids[i+1]])
		}
		if i < 8 {
			top = append(top, best)
		}
	}
	from, _ := strconv.Atoi(os.Getenv("PPL_FROM"))
	fmt.Printf("ppl %.3f over %d tokens (%.1f ms a token); first ids %v argmax %v\n", math.Exp(nll/float64(n-1-max(0, from-1))), n, time.Since(t0).Seconds()*1000/float64(n-1), ids[:8], top)
}

// coexist: an IRON export's prompt and the overlay's decode steps in turn in one process (the two
// hardware contexts sharing the NPU).
func coexist(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, exportDir, textPath string) {
	im, err := iron.Open(ctx, dev, exportDir, log.Printf)
	if err != nil {
		log.Fatal(err)
	}
	defer im.Close()
	if err := chat.OpenIronContextRows(im, exportDir); err != nil {
		log.Fatal(err)
	}
	fm, err := flmdec.Load(ctx, dev, k, *ckpt, *ngramPath, *cacheDir, nil)
	if err != nil {
		log.Fatal(err)
	}
	tok, err := tokenizer.Load(*ckpt + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(textPath)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))
	for round := 0; round < 3; round++ {
		t0 := time.Now()
		lg, err := im.Prompt(ctx, ids[round*256:(round+1)*256], round*256)
		if err != nil {
			log.Fatalf("round %d iron prompt: %v", round, err)
		}
		t1 := time.Now()
		for i := 0; i < 8; i++ {
			if _, err := fm.Step(ctx, ids[i]); err != nil {
				log.Fatalf("round %d flm step %d: %v", round, i, err)
			}
		}
		t2 := time.Now()
		lg2, err := im.Step(ctx, ids[(round+1)*256], (round+1)*256)
		if err != nil {
			log.Fatalf("round %d iron step: %v", round, err)
		}
		fmt.Printf("round %d: iron prompt %.0f ms (argmax %d), 8 flm steps %.0f ms, iron step %.0f ms (argmax %d)\n", round,
			t1.Sub(t0).Seconds()*1000, argmaxOf(lg), t2.Sub(t1).Seconds()*1000, time.Since(t2).Seconds()*1000, argmaxOf(lg2))
	}
}

func argmaxOf(x []float32) int {
	b := 0
	for i, v := range x {
		if v > x[b] {
			b = i
		}
	}
	return b
}

// handoff: an IRON export's prompt of P tokens, then n tokens fed one decode step at a time by
// the export's decode version, then the same by FastFlowLM's overlay on the IRON model's state
// (iron.Model.UseFLM); each one's perplexity of the fed tokens and how often they agree.
func handoff(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, exportDir, textPath string, n, P int) {
	im, err := iron.Open(ctx, dev, exportDir, log.Printf)
	if err != nil {
		log.Fatal(err)
	}
	defer im.Close()
	if err := chat.OpenIronContextRows(im, exportDir); err != nil {
		log.Fatal(err)
	}
	var fm *flmdec.Model
	own := false // the export's own overlay files and experts (OpenFLM), or the checkpoint's
	if _, err := os.Stat(exportDir + "/" + flmdec.ExportDir); err == nil {
		own = true
	} else if fm, err = flmdec.Load(ctx, dev, k, *ckpt, "", *cacheDir, nil); err != nil {
		log.Fatal(err)
	}
	tok, err := tokenizer.Load(exportDir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(textPath)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))
	run := func(name string) [][]float32 {
		lg, err := im.Prompt(ctx, ids[:P], 0)
		if err != nil {
			log.Fatal(err)
		}
		out := [][]float32{lg}
		t0 := time.Now()
		for i := 0; i < n; i++ {
			lg, err := im.Step(ctx, ids[P+i], P+i)
			if err != nil {
				log.Fatalf("%s step %d: %v", name, i, err)
			}
			out = append(out, lg)
		}
		var nll float64
		for i := 0; i < n; i++ {
			lg := out[i]
			mx := lg[0]
			for _, v := range lg {
				mx = max(mx, v)
			}
			var s float64
			for _, v := range lg {
				s += math.Exp(float64(v - mx))
			}
			nll += math.Log(s) + float64(mx) - float64(lg[ids[P+i]])
		}
		fmt.Printf("%s: ppl %.3f over %d tokens after the prompt, %.1f ms a step\n", name, math.Exp(nll/float64(n)), n,
			time.Since(t0).Seconds()*1000/float64(n))
		return out
	}
	var a [][]float32
	if os.Getenv("SKIP_IRON") == "" {
		a = run("iron decode")
	}
	if own {
		if _, err := im.OpenFLM(ctx); err != nil {
			log.Fatal(err)
		}
	} else if err := im.UseFLM(fm); err != nil {
		log.Fatal(err)
	}
	if f := os.Getenv("FLMDEC_CPUPROF"); f != "" {
		fh, err := os.Create(f)
		if err != nil {
			log.Fatal(err)
		}
		if _, err := im.Prompt(ctx, ids[:P], 0); err != nil { // the prompt outside the profile
			log.Fatal(err)
		}
		pprof.StartCPUProfile(fh)
		for i := 0; i < n; i++ {
			if _, err := im.Step(ctx, ids[P+i], P+i); err != nil {
				log.Fatal(err)
			}
		}
		pprof.StopCPUProfile()
		fh.Close()
		return
	}
	b := run("flm decode")
	if pr := im.FLMProf(); len(pr.Parts) > 0 {
		type kv struct {
			k string
			v time.Duration
		}
		var parts []kv
		var host time.Duration
		for k, v := range pr.Parts {
			parts = append(parts, kv{k, v})
			if !strings.HasPrefix(k, "npu ") {
				host += v
			}
		}
		sort.Slice(parts, func(i, j int) bool { return parts[i].v > parts[j].v })
		fmt.Printf("a step: %.1f ms, the NPU's phases %.1f, the host's parts %.1f\n", pr.Step.Seconds()*1000/float64(n),
			pr.NPU.Seconds()*1000/float64(n), host.Seconds()*1000/float64(n))
		for _, p := range parts {
			fmt.Printf("  %-18s %6.2f ms\n", p.k, p.v.Seconds()*1000/float64(n))
		}
	}
	if a == nil {
		return
	}
	agree := 0
	var cs float64
	for i := 1; i <= n; i++ {
		if argmaxOf(a[i]) == argmaxOf(b[i]) {
			agree++
		}
		var ab, aa, bb float64
		for j := range a[i] {
			ab += float64(a[i][j]) * float64(b[i][j])
			aa += float64(a[i][j]) * float64(a[i][j])
			bb += float64(b[i][j]) * float64(b[i][j])
		}
		cs += ab / math.Sqrt(aa*bb)
	}
	fmt.Printf("argmax agree %d of %d, mean logits cosine %.4f\n", agree, n, cs/float64(n))
	if own {
		return
	}
	// the overlay alone on the whole text: the same steps after its own prompt of single steps
	if err := fm.OwnState(*ngramPath); err != nil {
		log.Fatal(err)
	}
	var cs2 float64
	agree = 0
	for i := 0; i < P+n; i++ {
		lg, err := fm.Step(ctx, ids[i])
		if err != nil {
			log.Fatal(err)
		}
		if i >= P {
			j := i - P + 1
			if j > n {
				break
			}
			if argmaxOf(lg) == argmaxOf(b[j]) {
				agree++
			}
			var ab, aa, bb float64
			for t := range lg {
				ab += float64(lg[t]) * float64(b[j][t])
				aa += float64(lg[t]) * float64(lg[t])
				bb += float64(b[j][t]) * float64(b[j][t])
			}
			cs2 += ab / math.Sqrt(aa*bb)
		}
	}
	fmt.Printf("flm on the iron prompt's state against flm alone: argmax agree %d of %d, mean logits cosine %.4f\n", agree, n, cs2/float64(n))
}

// roundtrip: whether the state FastFlowLM's steps write is the IRON model's: a prompt (0-255),
// 64 steps (256-319) by the export's decode or by the overlay, a prompt chunk (320-575), then 32
// decode steps (576-607) by the export's decode, their perplexity either way.
func roundtrip(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, exportDir, textPath string) {
	im, err := iron.Open(ctx, dev, exportDir, log.Printf)
	if err != nil {
		log.Fatal(err)
	}
	defer im.Close()
	if err := chat.OpenIronContextRows(im, exportDir); err != nil {
		log.Fatal(err)
	}
	// the export's own overlay files and experts (OpenFLM), or the checkpoint's
	var fm *flmdec.Model
	own := false
	if _, err := os.Stat(exportDir + "/" + flmdec.ExportDir); err == nil {
		own = true
	} else if fm, err = flmdec.Load(ctx, dev, k, *ckpt, "", *cacheDir, nil); err != nil {
		log.Fatal(err)
	}
	useFLM := func() {
		if own {
			if ok, err := im.OpenFLM(ctx); err != nil || !ok {
				log.Fatalf("FastFlowLM's overlays: %v (%v)", err, ok)
			}
		} else if err := im.UseFLM(fm); err != nil {
			log.Fatal(err)
		}
	}
	tok, err := tokenizer.Load(exportDir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(textPath)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))
	nllOf := func(lg []float32, want int32) float64 {
		mx := lg[0]
		for _, v := range lg {
			mx = max(mx, v)
		}
		var s float64
		for _, v := range lg {
			s += math.Exp(float64(v - mx))
		}
		return math.Log(s) + float64(mx) - float64(lg[want])
	}
	for _, flm := range []bool{false, true} {
		if _, err := im.Prompt(ctx, ids[:256], 0); err != nil {
			log.Fatal(err)
		}
		if flm {
			useFLM()
		}
		var mid float64
		var lg []float32
		for p := 256; p < 320; p++ {
			if p > 256 {
				mid += nllOf(lg, ids[p])
			}
			if lg, err = im.Step(ctx, ids[p], p); err != nil {
				log.Fatal(err)
			}
		}
		if err := im.UseFLM(nil); err != nil {
			log.Fatal(err)
		}
		if lg, err = im.Prompt(ctx, ids[320:576], 320); err != nil {
			log.Fatal(err)
		}
		var nll float64
		for p := 576; p < 608; p++ {
			nll += nllOf(lg, ids[p])
			if lg, err = im.Step(ctx, ids[p], p); err != nil {
				log.Fatal(err)
			}
		}
		fmt.Printf("steps 256-319 by flm %v: their ppl %.3f; iron's decode after the next chunk: ppl %.3f\n", flm,
			math.Exp(mid/63), math.Exp(nll/32))
	}
}

// q4kFile writes the Q4_K units ([rows/32][K/256]) of a float32 matrix file (rows x K).
func q4kFile(in, out string, rows, K int) {
	b, err := os.ReadFile(in)
	if err != nil {
		log.Fatal(err)
	}
	w := make([]float32, rows*K)
	for i := range w {
		w[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	o := make([]byte, rows/32*(K/256)*unit)
	for r := 0; r < rows/32; r++ {
		for c := 0; c < K/256; c++ {
			flmdec.QuantizeQ4KUnit(o[(r*(K/256)+c)*unit:], w[r*32*K+c*256:], K)
		}
	}
	if err := os.WriteFile(out, o, 0o644); err != nil {
		log.Fatal(err)
	}
}

// promptcmp: an IRON export's prompt of 256 tokens against the overlay alone stepping through
// them (its own state, the checkpoint's): the logits after the last.
func promptcmp(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, exportDir, textPath string) {
	im, err := iron.Open(ctx, dev, exportDir, log.Printf)
	if err != nil {
		log.Fatal(err)
	}
	defer im.Close()
	if err := chat.OpenIronContextRows(im, exportDir); err != nil {
		log.Fatal(err)
	}
	tok, err := tokenizer.Load(exportDir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(textPath)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))
	var outs [][]float32
	for _, n := range []int{64, 128, 256} {
		lg, err := im.Prompt(ctx, ids[:n], 0)
		if err != nil {
			log.Fatal(err)
		}
		outs = append(outs, lg)
	}
	fm, err := flmdec.Load(ctx, dev, k, *ckpt, *ngramPath, *cacheDir, nil)
	if err != nil {
		log.Fatal(err)
	}
	j := 0
	for i := 0; i < 256; i++ {
		lg, err := fm.Step(ctx, ids[i])
		if err != nil {
			log.Fatal(err)
		}
		if i+1 == []int{64, 128, 256}[j] {
			a := outs[j]
			var ab, aa, bb float64
			for t := range lg {
				ab += float64(lg[t]) * float64(a[t])
				aa += float64(a[t]) * float64(a[t])
				bb += float64(lg[t]) * float64(lg[t])
			}
			fmt.Printf("after %d tokens: iron prompt vs flm alone: cosine %.4f, argmax %d / %d\n", i+1, ab/math.Sqrt(aa*bb), argmaxOf(a), argmaxOf(lg))
			j++
			if j == 3 {
				break
			}
		}
	}
}

// stress: an IRON export's prompt chunk (256 tokens from 0) chunks times, then steps decode steps
// of its own decode version: the calls that fail (an NPU timeout), each with its command.
func stress(ctx context.Context, dev *bonsaiai.Device, exportDir, textPath string, chunks, steps int) {
	again := 0 // commands run again after a timeout (the model's log)
	im, err := iron.Open(ctx, dev, exportDir, func(f string, a ...any) {
		if strings.Contains(f, "run again") {
			again++
			fmt.Printf(f+"\n", a...)
		}
	})
	if err != nil {
		log.Fatal(err)
	}
	defer im.Close()
	if err := chat.OpenIronContextRows(im, exportDir); err != nil {
		log.Fatal(err)
	}
	tok, err := tokenizer.Load(exportDir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(textPath)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))
	bad, wrong := 0, 0
	t0 := time.Now()
	const texts = 16 // the chunks' texts in turn: each one's logits the same every time
	ref := make([][]float32, texts)
	for c := 0; c < chunks; c++ {
		t := c % texts
		off := (t * 997) % (len(ids) - 256)
		before := again
		lg, err := im.Prompt(ctx, ids[off:off+256], 0)
		if err != nil {
			bad++
			fmt.Printf("chunk %d: %v\n", c, err)
			continue
		}
		if ref[t] == nil && again == before {
			ref[t] = append([]float32(nil), lg...)
		} else if ref[t] != nil {
			var d float32
			for i := range lg {
				d = max(d, float32(math.Abs(float64(lg[i]-ref[t][i]))))
			}
			if d != 0 {
				wrong++
				fmt.Printf("chunk %d: logits differ from the first run's by %g (run again: %v)\n", c, d, again != before)
			}
		}
	}
	fmt.Printf("%d chunks, %d failed, %d with other logits, %d commands run again, %.0f ms each\n", chunks, bad, wrong, again,
		time.Since(t0).Seconds()*1000/float64(max(1, chunks)))
	if _, err := im.Prompt(ctx, ids[:256], 0); err != nil {
		log.Fatal(err)
	}
	bad = 0
	t0 = time.Now()
	for i := 0; i < steps; i++ {
		if _, err := im.Step(ctx, ids[256+i%1024], 256+i); err != nil {
			bad++
			fmt.Printf("step %d: %v\n", i, err)
			break
		}
	}
	fmt.Printf("%d steps, %d failed, %.1f ms each\n", steps, bad, time.Since(t0).Seconds()*1000/float64(max(1, steps)))
}

// dqTest: products on the prefill overlay against the host (FastFlowLM's FLM_Xclbin/Qwen4/
// prefill_overlay, driven by flmdec.Prefill): dense Q8_0 rounds packed as the decode overlay's,
// and an expert's Q4_K tables in bonsaiai's layout.
func dqTest(ctx context.Context, dev *bonsaiai.Device, rows int) {
	kr, err := dev.Kernel()
	if err != nil {
		log.Fatal(err)
	}
	prog, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Prefill})
	if err != nil {
		log.Fatal(err)
	}
	defer prog.Close()
	names := prog.Kernels()
	k, err := prog.Kernel(names[0])
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("kernel %s, args %v\n", names[0], k.Args())
	pf, err := flmdec.NewPrefill(dev, k, 64<<20)
	if err != nil {
		log.Fatal(err)
	}
	defer pf.Close()
	rng := rand.New(rand.NewPCG(1, 2))
	bf := func(v float32) float32 { return roundBF16(v) }
	putX := func(x []float32, T, covered, K, din int) { // rows of K, each padded to din, zeros past T
		b := pf.A.Bytes()
		clear(b[:covered*din*2])
		for t := 0; t < T; t++ {
			for j := 0; j < K; j++ {
				binary.LittleEndian.PutUint16(b[2*(t*din+j):], bf16bits(x[t*K+j]))
			}
		}
		flmdec.Flush(pf.A, covered*din*2)
	}
	rel := func(got, want []float32) float64 {
		var e, s float64
		for i := range want {
			d := float64(got[i] - want[i])
			e += d * d
			s += float64(want[i]) * float64(want[i])
		}
		return math.Sqrt(e / s)
	}
	covered := flmdec.DQRows(rows)
	dense := func(name string, N, K, force int, glu bool, ds float32) {
		r, err := flmdec.Plan(N, K, 0, force, true)
		if err != nil {
			log.Fatal(err)
		}
		w := make([]float32, N*K)
		for i := range w {
			w[i] = float32(rng.NormFloat64()) * 0.02
		}
		wb, err := dev.AllocBuffer(r.Bytes() + flmdec.PkSlack)
		if err != nil {
			log.Fatal(err)
		}
		defer wb.Close()
		part := flmdec.Part{Q: flmdec.QuantizeQ8(w, N, K), N: N, DS: ds}
		if err := r.Pack(wb.Bytes(), part); err != nil {
			log.Fatal(err)
		}
		wb.SyncToDevice(0, wb.Size())
		x := make([]float32, rows*K)
		for i := range x {
			x[i] = bf(float32(rng.NormFloat64()))
		}
		din := (K + 511) / 512 * 512
		putX(x, rows, covered, K, din)
		act, cols := flmdec.ActNone, N
		if glu {
			act, cols = flmdec.ActGLU, N/2
		}
		dq := r.DQ(0)
		passCols := 512
		if glu {
			passCols = 256
		}
		groups := (N/16 + 3) / 4
		if glu {
			groups = N / 16 / 4
		}
		pitch := (groups + 7) / 8 * passCols
		dt := time.Hour
		for it := 0; it < 12; it++ {
			t0 := time.Now()
			if err := pf.RunDense(ctx, pf.B, pf.A, wb, dq, uint32(rows), uint32(pitch), uint32(din), act); err != nil {
				log.Fatalf("%s: %v", name, err)
			}
			d := time.Since(t0)
			if os.Getenv("DQ_TIMES") != "" {
				fmt.Printf(" %.1f", d.Seconds()*1000)
			}
			dt = min(dt, d)
		}
		if os.Getenv("DQ_TIMES") != "" {
			fmt.Println()
		}
		y := flmdec.Read(pf.B, covered*pitch*2)
		var worst float64
		for t := 0; t < rows; t++ {
			ref := r.CPU(wb.Bytes(), x[t*K:(t+1)*K])
			want := ref
			if glu {
				want = make([]float32, cols)
				for i := range want {
					g := ref[i]
					want[i] = g / (1 + float32(math.Exp(float64(-g)))) * ref[cols+i]
				}
			}
			got := make([]float32, cols)
			for i := range got {
				got[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(y[2*(t*pitch+i):])) << 16)
			}
			worst = max(worst, rel(got, want))
		}
		fmt.Printf("%-28s %4d rows: %.2f ms, worst row's rel diff from the host's of the same units %.4f\n", name, rows, dt.Seconds()*1000, worst)
	}
	dense("out Q8 4096 -> 2048", 2048, 4096, 0, false, 0)
	dense("mHC down Q8 8192 -> 256", 256, 8192, 0, false, 0.25)
	dense("mHC up Q8 256 -> 8192", 8192, 256, 0, false, 0)
	dense("shexp gate|up GLU 2048 -> 512", 1024, 2048, 0, true, 0)
	dense("shexp down Q8 512 -> 2048", 2048, 512, 0, false, 0)
	dense("in_proj GDN 2048 -> 12352", 12352, 2048, 4, false, 0)
	dense("in_proj attn 2048 -> 9856", 9856, 2048, 4, false, 0)
	dense("LM head 2048 -> 4096 rows", 4096, 2048, 0, false, 0)
}

func bf16bits(f float32) uint16 {
	u := math.Float32bits(f)
	u += 0x7FFF + (u>>16)&1
	return uint16(u >> 16)
}

// promptTest: the checkpoint's first tokens of a text as one pass on the prefill overlay
// (flmdec.Model.PromptAt) against the same tokens a decode step at a time, both on the model's own
// state: the logits after the last, and the next steps' after either.
func promptTest(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, path string, T, more int) {
	kr, err := dev.Kernel()
	if err != nil {
		log.Fatal(err)
	}
	prog, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Prefill})
	if err != nil {
		log.Fatal(err)
	}
	defer prog.Close()
	pk, err := prog.Kernel(prog.Kernels()[0])
	if err != nil {
		log.Fatal(err)
	}
	m, err := flmdec.LoadWith(ctx, dev, k, *ckpt, flmdec.Options{NGram: *ngramPath, Cache: *cacheDir, Prefill: pk, PrefillRows: max(T, 64)})
	if err != nil {
		log.Fatal(err)
	}
	tok, err := tokenizer.Load(*ckpt + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))
	cos := func(a, b []float32) float64 {
		var ab, aa, bb float64
		for i := range a {
			ab += float64(a[i]) * float64(b[i])
			aa += float64(a[i]) * float64(a[i])
			bb += float64(b[i]) * float64(b[i])
		}
		return ab / math.Sqrt(aa*bb)
	}
	var steps [][]float32
	t0 := time.Now()
	for i := 0; i < T+more; i++ {
		lg, err := m.Step(ctx, ids[i])
		if err != nil {
			log.Fatal(err)
		}
		if i >= T-1 {
			steps = append(steps, lg)
		}
	}
	fmt.Printf("%d decode steps: %.1f ms each\n", T+more, time.Since(t0).Seconds()*1000/float64(T+more))
	var best time.Duration
	var lg []float32
	for it := 0; it < 3; it++ {
		m.Reset()
		t0 = time.Now()
		if lg, err = m.PromptAt(ctx, ids[:T], 0); err != nil {
			log.Fatal(err)
		}
		if d := time.Since(t0); it == 0 || d < best {
			best = d
		}
	}
	fmt.Printf("a pass of %d tokens: %.0f ms (%.0f tokens/s); logits after it against the steps': cosine %.4f, argmax %d / %d\n", T,
		best.Seconds()*1000, float64(T)/best.Seconds(), cos(lg, steps[0]), argmaxOf(lg), argmaxOf(steps[0]))
	nll := func(lg []float32, want int32) float64 {
		mx := lg[0]
		for _, v := range lg {
			mx = max(mx, v)
		}
		var s float64
		for _, v := range lg {
			s += math.Exp(float64(v - mx))
		}
		return math.Log(s) + float64(mx) - float64(lg[want])
	}
	na, nb, agree := nll(steps[0], ids[T]), nll(lg, ids[T]), 0
	for i := 0; i < more; i++ {
		lg, err := m.StepAt(ctx, ids[T+i], T+i)
		if err != nil {
			log.Fatal(err)
		}
		if i < 4 {
			fmt.Printf("  step %d after the pass: cosine %.4f, argmax %d / %d\n", i, cos(lg, steps[1+i]), argmaxOf(lg), argmaxOf(steps[1+i]))
		}
		if argmaxOf(lg) == argmaxOf(steps[1+i]) {
			agree++
		}
		if i+1 < more {
			na += nll(steps[1+i], ids[T+i+1])
			nb += nll(lg, ids[T+i+1])
		}
	}
	fmt.Printf("the %d tokens after: perplexity %.3f after the steps, %.3f after the pass; argmax agree %d of %d\n", more,
		math.Exp(na/float64(more)), math.Exp(nb/float64(more)), agree, more)
	if pr := m.Prof; len(pr.Parts) > 0 {
		type kv struct {
			k string
			v time.Duration
		}
		var parts []kv
		for k, v := range pr.Parts {
			if strings.Contains(k, "prompt") {
				parts = append(parts, kv{k, v})
			}
		}
		sort.Slice(parts, func(i, j int) bool { return parts[i].v > parts[j].v })
		for _, p := range parts {
			fmt.Printf("  %-34s %7.1f ms a pass\n", p.k, p.v.Seconds()*1000/3)
		}
	}
}

// pair: an export's prompt of P tokens and n decode steps by IRON alone (its prompt and decode
// versions) against the same on FastFlowLM's overlays (the prefill overlay's passes, the decode
// overlay's steps: iron.Model.OpenFLM), each on its own model: the logits after the prompt and
// after each step, and the prompts' times.
func pair(ctx context.Context, dev *bonsaiai.Device, exportDir, textPath string, P, n int) {
	tok, err := tokenizer.Load(exportDir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(textPath)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))
	run := func(flm bool) ([][]float32, time.Duration) {
		im, err := iron.Open(ctx, dev, exportDir, nil)
		if err != nil {
			log.Fatal(err)
		}
		defer im.Close()
		if err := chat.OpenIronContextRows(im, exportDir); err != nil {
			log.Fatal(err)
		}
		if flm {
			if ok, err := im.OpenFLM(ctx); err != nil || !ok {
				log.Fatalf("FastFlowLM's overlays: %v (%v)", err, ok)
			}
		}
		var best time.Duration
		var lg []float32
		if f := os.Getenv("FLMDEC_CPUPROF"); f != "" && flm {
			fh, err := os.Create(f)
			if err != nil {
				log.Fatal(err)
			}
			pprof.StartCPUProfile(fh)
			defer pprof.StopCPUProfile()
		}
		for it := 0; it < 3; it++ {
			t0 := time.Now()
			if lg, err = im.Prompt(ctx, ids[:P], 0); err != nil {
				log.Fatal(err)
			}
			if d := time.Since(t0); it == 0 || d < best {
				best = d
			}
		}
		pprof.StopCPUProfile()
		out := [][]float32{lg}
		for i := 0; i < n; i++ {
			if lg, err = im.Step(ctx, ids[P+i], P+i); err != nil {
				log.Fatal(err)
			}
			out = append(out, lg)
		}
		if pr := im.FLMProf(); len(pr.Parts) > 0 {
			type kv struct {
				k string
				v time.Duration
			}
			var parts []kv
			var npu, host time.Duration
			for k, v := range pr.Parts {
				if strings.Contains(k, "prompt") {
					parts = append(parts, kv{k, v})
					if strings.HasPrefix(k, "npu ") {
						npu += v
					} else {
						host += v
					}
				}
			}
			sort.Slice(parts, func(i, j int) bool { return parts[i].v > parts[j].v })
			fmt.Printf("a prompt of %d tokens on the prefill overlay: the NPU's runs %.0f ms, the host's parts %.0f ms\n", P,
				npu.Seconds()*1000/3, host.Seconds()*1000/3)
			for _, p := range parts {
				fmt.Printf("  %-36s %7.1f ms\n", p.k, p.v.Seconds()*1000/3)
			}
		}
		return out, best
	}
	if os.Getenv("SKIP_IRON") != "" { // the overlays' alone: PAIR_SAVE writes the logits, PAIR_REF compares with a file of them
		b, tb := run(true)
		fmt.Printf("prompt of %d tokens: FastFlowLM's overlays %.0f ms (%.0f tokens/s), argmax %d\n", P, tb.Seconds()*1000, float64(P)/tb.Seconds(), argmaxOf(b[0]))
		raw := make([]byte, 0, 4*len(b)*len(b[0]))
		for _, lg := range b {
			for _, v := range lg {
				raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(v))
			}
		}
		if f := os.Getenv("PAIR_SAVE"); f != "" {
			if err := os.WriteFile(f, raw, 0o644); err != nil {
				log.Fatal(err)
			}
		}
		if f := os.Getenv("PAIR_REF"); f != "" {
			ref, err := os.ReadFile(f)
			if err != nil || len(ref) != len(raw) {
				log.Fatalf("%s: %v (%d bytes, %d here)", f, err, len(ref), len(raw))
			}
			agree, same := 0, 0
			var worst float64 = 1
			V := len(b[0])
			nll := func(lg []float32, id int32) float64 {
				mx := lg[0]
				for _, v := range lg {
					mx = max(mx, v)
				}
				var s float64
				for _, v := range lg {
					s += math.Exp(float64(v - mx))
				}
				return math.Log(s) + float64(mx) - float64(lg[id])
			}
			var nllRef, nllNow, mean float64
			for i := range b {
				r := make([]float32, V)
				for j := range r {
					r[j] = math.Float32frombits(binary.LittleEndian.Uint32(ref[4*(i*V+j):]))
				}
				nllRef += nll(r, ids[P+i])
				nllNow += nll(b[i], ids[P+i])
				var ab, aa, bb float64
				eq := true
				for j := range r {
					ab += float64(r[j]) * float64(b[i][j])
					aa += float64(r[j]) * float64(r[j])
					bb += float64(b[i][j]) * float64(b[i][j])
					eq = eq && r[j] == b[i][j]
				}
				if eq {
					same++
				}
				if argmaxOf(r) == argmaxOf(b[i]) {
					agree++
				}
				worst = min(worst, ab/math.Sqrt(aa*bb))
				mean += ab / math.Sqrt(aa*bb) / float64(len(b))
			}
			fmt.Printf("against %s: %d of %d logits rows bit-identical, argmax agree %d, cosine mean %.6f worst %.6f; perplexity of the %d tokens %.3f, the file's %.3f\n",
				f, same, len(b), agree, mean, worst, len(b), math.Exp(nllNow/float64(len(b))), math.Exp(nllRef/float64(len(b))))
		}
		return
	}
	a, ta := run(false)
	b, tb := run(true)
	fmt.Printf("prompt of %d tokens: iron %.0f ms (%.0f tokens/s), FastFlowLM's overlays %.0f ms (%.0f tokens/s)\n", P,
		ta.Seconds()*1000, float64(P)/ta.Seconds(), tb.Seconds()*1000, float64(P)/tb.Seconds())
	agree := 0
	for i := range a {
		var ab, aa, bb float64
		for j := range a[i] {
			ab += float64(a[i][j]) * float64(b[i][j])
			aa += float64(a[i][j]) * float64(a[i][j])
			bb += float64(b[i][j]) * float64(b[i][j])
		}
		if argmaxOf(a[i]) == argmaxOf(b[i]) {
			agree++
		}
		if i < 4 {
			fmt.Printf("  logits %d (0: after the prompt): cosine %.4f, argmax %d / %d\n", i, ab/math.Sqrt(aa*bb), argmaxOf(a[i]), argmaxOf(b[i]))
		}
	}
	fmt.Printf("argmax agree %d of %d\n", agree, len(a))
}

// rewind: a prompt of P tokens on FastFlowLM's overlays in passes over the chunks' boundaries, then
// the tokens from each boundary run again from the state's slot written there within the pass: the
// logits after the last token the same either way.
func rewind(ctx context.Context, dev *bonsaiai.Device, exportDir, textPath string, P int) {
	tok, err := tokenizer.Load(exportDir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(textPath)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))
	im, err := iron.Open(ctx, dev, exportDir, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer im.Close()
	if err := chat.OpenIronContextRows(im, exportDir); err != nil {
		log.Fatal(err)
	}
	if ok, err := im.OpenFLM(ctx); err != nil || !ok {
		log.Fatalf("FastFlowLM's overlays: %v (%v)", err, ok)
	}
	t0 := time.Now()
	lg, err := im.Prompt(ctx, ids[:P], 0)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("prompt of %d tokens: %.0f ms (%.0f tokens/s), argmax %d\n", P, time.Since(t0).Seconds()*1000, float64(P)/time.Since(t0).Seconds(), argmaxOf(lg))
	for b := (P - 1) / 256 * 256; b > 0 && b >= P-4*256; b -= 256 {
		t0 = time.Now()
		lg2, err := im.Prompt(ctx, ids[b:P], b)
		if err != nil {
			fmt.Printf("  from %d: %v\n", b, err)
			continue
		}
		var ab, aa, bb float64
		for j := range lg {
			ab += float64(lg[j]) * float64(lg2[j])
			aa += float64(lg[j]) * float64(lg[j])
			bb += float64(lg2[j]) * float64(lg2[j])
		}
		fmt.Printf("  again from %d (%d tokens, %.0f ms): cosine %.5f, argmax %d\n", b, P-b, time.Since(t0).Seconds()*1000, ab/math.Sqrt(aa*bb), argmaxOf(lg2))
	}
}

// swCost: what a run on the prefill overlay costs before its products: a run of one write, of the
// op switch as FastFlowLM writes it (a command a register), and of the switch with the writes of
// registers that follow each other as block writes.
func swCost(ctx context.Context, dev *bonsaiai.Device) {
	kr, err := dev.Kernel()
	if err != nil {
		log.Fatal(err)
	}
	prog, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Prefill})
	if err != nil {
		log.Fatal(err)
	}
	defer prog.Close()
	pk, err := prog.Kernel(prog.Kernels()[0])
	if err != nil {
		log.Fatal(err)
	}
	pf, err := flmdec.NewPrefill(dev, pk, 1<<20)
	if err != nil {
		log.Fatal(err)
	}
	defer pf.Close()
	b := overlay.Qwen4PrefillSwitch
	raw := make([]uint32, len(b)/4-4)
	for i := range raw {
		raw[i] = binary.LittleEndian.Uint32(b[16+4*i:])
	}
	n := int(binary.LittleEndian.Uint32(b[8:]))
	// the merged form
	var merged []uint32
	mn := 0
	last := -1 // the index in merged of the block write being extended
	var lastEnd uint32
	for i := 0; i < len(raw); {
		switch raw[i] & 0xff {
		case 0:
			addr, v := raw[i+2], raw[i+4]
			if last >= 0 && addr == lastEnd && merged[last+3] < 4*200 {
				merged = append(merged, v)
				merged[last+3] += 4
			} else {
				last = len(merged)
				merged = append(merged, 1, 0, addr, 5*4, v)
				mn++
			}
			lastEnd = addr + 4
			i += 6
		case 3:
			merged = append(merged, raw[i:i+7]...)
			mn++
			last = -1
			i += 7
		default:
			log.Fatalf("command %#x in the switch", raw[i])
		}
	}
	time1 := func(name string, mk func(s *npuseq.Seq)) {
		var s npuseq.Seq
		mk(&s)
		w := s.Words()
		best := time.Hour
		var sum time.Duration
		for it := 0; it < 200; it++ {
			t0 := time.Now()
			if err := pf.RunWords(ctx, pf.B, pf.A, pf.A, w); err != nil {
				log.Fatalf("%s: %v", name, err)
			}
			d := time.Since(t0)
			best = min(best, d)
			if it >= 100 {
				sum += d
			}
		}
		fmt.Printf("%-44s %6d words: best %.3f ms, mean %.3f ms\n", name, len(w), best.Seconds()*1000, sum.Seconds()*1000/100)
	}
	time1("one write", func(s *npuseq.Seq) { s.Write32(npuseq.Tile{Col: 0, Row: 2}, 64768, 0) })
	time1("the switch", func(s *npuseq.Seq) { s.Raw(raw, n) })
	time1("the switch, block writes", func(s *npuseq.Seq) { s.Raw(merged, mn) })
	time1("the switch twice", func(s *npuseq.Seq) { s.Raw(raw, n); s.Raw(raw, n) })
}
