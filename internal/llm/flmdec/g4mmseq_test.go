package flmdec

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// TestG4FastMMGold checks the 8-column GEMM's sequences and its X packing against FastFlowLM's
// (testdata/g4mm_gold.bin.gz: tools/amd/flm/gemma4-mm-gold.cpp).
func TestG4FastMMGold(t *testing.T) {
	gold := readGold(t, "testdata/g4mm_gold.bin.gz")
	type mm struct{ L, Din, Dout, w, y, act int }
	for _, m := range []mm{
		{512, 2560, 3072, 0, 0, 0}, {1024, 2560, 6144, 5120, 0, 0}, {512, 2048, 2560, 40960, 2560 * 512, 0},
		{512, 4096, 2560, 0, 0, 0}, {1024, 2560, 10240, 0, 0, 2}, {512, 10240, 2560, 1024, 0, 0},
	} {
		name := fmt.Sprintf("mm %d %d %d %d %d %d", m.L, m.Din, m.Dout, m.w, m.y, m.act)
		want, ok := gold[name]
		if !ok {
			t.Fatalf("no gold %q", name)
		}
		var q npuseq.Seq
		G4FastMMSeq(&q, m.L, m.Din, m.Dout, m.w, m.y, m.act, nil)
		if err := q.Err(); err != nil {
			t.Error(err)
		}
		got := q.Words()
		if len(got) != len(want) {
			t.Errorf("%s: %d words, gold %d", name, len(got), len(want))
		}
		for i := range min(len(got), len(want)) {
			if got[i] != want[i] {
				t.Errorf("%s: word %d %#x, gold %#x", name, i, got[i], want[i])
				break
			}
		}
	}
	pk := gold["pack_x_bfp 200 256 1024"]
	raw := make([]byte, 4*len(pk))
	for i, v := range pk {
		binary.LittleEndian.PutUint32(raw[4*i:], v)
	}
	const R, Rp, K = 200, 256, 1024
	x := make([]float32, R*K)
	for i := range x {
		x[i] = bf16f(binary.LittleEndian.Uint16(raw[2*i:]))
	}
	got := make([]byte, g4XBFPBytes(Rp, K))
	packXBFP(got, x, R, Rp, K)
	want := raw[2*R*K : 2*R*K+len(got)]
	if !bytes.Equal(got, want) {
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("pack_x_bfp: byte %d %#x, gold %#x", i, got[i], want[i])
			}
		}
	}
}

// TestBFPBlocksAVX512 checks the AVX-512 packing against bfpBlock8 on values of every kind
// (zeros, subnormals, signs, exponents far apart) and packXBFP against packXBFPFn.
func TestBFPBlocksAVX512(t *testing.T) {
	if !havePackAVX512 {
		t.Skip("no AVX-512")
	}
	r := rand.New(rand.NewPCG(3, 4))
	const K = 512
	x := make([]float32, 300*K)
	for i := range x {
		switch r.IntN(8) {
		case 0:
			x[i] = 0
		case 1:
			x[i] = math.Float32frombits(r.Uint32() & 0x807FFFFF) // subnormal
		case 2:
			x[i] = float32(r.NormFloat64()) * 1e-20
		default:
			x[i] = float32(r.NormFloat64()) * float32(math.Pow(10, float64(r.IntN(6)-3)))
		}
	}
	want := make([]byte, g4XBFPBytes(384, K))
	got := make([]byte, len(want))
	packXBFPFn(want, 300, 384, K, func(rr, k0 int, v *[8]float32) { copy(v[:], x[rr*K+k0:rr*K+k0+8]) })
	packXBFP(got, x, 300, 384, K)
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("byte %d %#x, bfpBlock8's %#x", i, got[i], want[i])
		}
	}
}

// TestPackXBFP16 checks packXBFP16 (AVX-512) against packXBFPFn on bf16 rows and their products.
func TestPackXBFP16(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	const K, R = 512, 300
	a, b := make([]uint16, R*K), make([]uint16, R*K)
	for i := range a {
		a[i] = bf16(float32(r.NormFloat64()) * float32(math.Pow(10, float64(r.IntN(5)-2))))
		b[i] = bf16(float32(r.NormFloat64()))
	}
	for _, mul := range []bool{false, true} {
		var bb []uint16
		if mul {
			bb = b
		}
		want := make([]byte, g4XBFPBytes(384, K))
		got := make([]byte, len(want))
		packXBFPFn(want, R, 384, K, func(rr, k0 int, v *[8]float32) {
			for e := range v {
				v[e] = bf16f(a[rr*K+k0+e])
				if mul {
					v[e] *= bf16f(b[rr*K+k0+e])
				}
			}
		})
		packXBFP16(got, a, bb, R, 384, K)
		if !bytes.Equal(got, want) {
			t.Errorf("mul %v: differs", mul)
		}
	}
}
