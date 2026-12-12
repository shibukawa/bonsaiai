package flmdec

import (
	"encoding/binary"
	"math"
)

// The weights of AMD FastFlowLM's Qwen3.5-4B decode overlay as its device buffers hold them, made from
// a release's tensors (the transforms checked against FastFlowLM's own Qwen3.5-4B file, its
// flm_q4k_high_precision model.q4nx): every projection in q4_k chunks of 32 rows x 256 in-features
// (4736 bytes: u8 scales [g 8][r 32], u8 mins, the codes a column at a time (16 bytes a column,
// row r's in byte r/2, the even row the low nibble), bf16 S and M a row, w = S sc q + M mn), the
// bands of a matrix two by two (reorder_cpy); alpha and beta in q8_0 chunks (8704 bytes: bf16
// scales [g][r], int8 codes a column at a time); the norms (1 + w but the gated norm's) and the
// convolution's taps (tap-major) in bf16; A (-exp(A_log)) and dt_bias in float32.

// f35Chunk4 writes rows 32 x 256 of w (row r at w[r*stride:]) as a q4_k chunk, fitted as FastFlowLM's
// own requantizer fits one (lm_head_q4k.hpp: each group of 32 by weighted least squares over 21
// scales, weighted sqrt(mean x^2) + |x|; then a row's 8 scales and 8 mins as a bf16 times u8 each,
// of 3 candidates the least error; the codes against those). imp, where not nil, multiplies a
// column's weight (the importance of its input, mean x^2 of the activations: imatrix).
func f35Chunk4(dst []byte, w []float32, stride int) { f35Chunk4Imp(dst, w, stride, nil) }

func f35Chunk4Imp(dst []byte, w []float32, stride int, imp []float32) {
	clear(dst[:f35Q4K])
	for r := 0; r < 32; r++ {
		x := w[r*stride : r*stride+256]
		var t, u [8]float32
		for g := 0; g < 8; g++ {
			var gi []float32
			if imp != nil {
				gi = imp[32*g : 32*g+32]
			}
			t[g], u[g] = flmFitGroup(x[32*g:32*g+32], gi)
		}
		S, sp := flmRefit(t)
		Mh, mp := flmRefit(u)
		Sf, Mf := bfF(S), bfF(Mh)
		binary.LittleEndian.PutUint16(dst[4608+2*r:], S)
		binary.LittleEndian.PutUint16(dst[4672+2*r:], bf16(-Mf))
		for g := 0; g < 8; g++ {
			dst[g*32+r], dst[256+g*32+r] = sp[g], mp[g]
			d, dm := Sf*float32(sp[g]), Mf*float32(mp[g])
			for i := 0; i < 32; i++ {
				c := 32*g + i
				q := 0
				if d > 0 {
					q = int(max(0, min(15, float32(math.RoundToEven(float64((x[c]+dm)/d))))))
				}
				dst[512+c*16+r/2] |= byte(q) << ((r & 1) * 4)
			}
		}
	}
}

func bfF(h uint16) float32 { return math.Float32frombits(uint32(h) << 16) }

// flmFitGroup is fit_group: x ~= scale q - umin, q on 0..15.
func flmFitGroup(x, imp []float32) (scale, umin float32) {
	mn, mx := x[0], x[0]
	var sx2 float32
	for _, v := range x {
		mn, mx = min(mn, v), max(mx, v)
		sx2 += v * v
	}
	mn = min(mn, 0)
	if mx == mn {
		return 0, -mn
	}
	av := float32(math.Sqrt(float64(sx2 / 32)))
	var wt [32]float32
	for i, v := range x {
		wt[i] = av + float32(math.Abs(float64(v)))
		if imp != nil {
			wt[i] *= imp[i]
		}
	}
	errOf := func(s, m float32) float32 {
		var e float32
		for i, v := range x {
			q := float32(0)
			if s > 0 {
				q = max(0, min(15, float32(math.RoundToEven(float64((v-m)/s)))))
			}
			d := s*q + m - v
			e += wt[i] * d * d
		}
		return e
	}
	bs, bm := (mx-mn)/15, mn
	be := errOf(bs, bm)
	for is := 0; is <= 20; is++ {
		isc := (-1 + 0.1*float32(is) + 15) / (mx - mn)
		var sw, sxv, sl, sl2, sxl float32
		for i, v := range x {
			l := max(0, min(15, float32(math.RoundToEven(float64(isc*(v-mn))))))
			sw += wt[i]
			sxv += wt[i] * v
			sl += wt[i] * l
			sl2 += wt[i] * l * l
			sxl += wt[i] * l * v
		}
		D := sw*sl2 - sl*sl
		if D <= 0 {
			continue
		}
		s, m := (sw*sxl-sxv*sl)/D, (sl2*sxv-sl*sxl)/D
		if m > 0 {
			m = 0
			s = 0
			if sl2 > 0 {
				s = sxl / sl2
			}
		}
		if s <= 0 {
			continue
		}
		if e := errOf(s, m); e < be {
			be, bs, bm = e, s, m
		}
	}
	return bs, -bm
}

// flmRefit is refit: t (>= 0) as a bf16 P times u8 p_j, of 3 candidates P the least error.
func flmRefit(t [8]float32) (uint16, [8]byte) {
	var tmax float32
	for _, v := range t {
		tmax = max(tmax, v)
	}
	var best [8]byte
	if tmax == 0 {
		return 0, best
	}
	h0 := bf16Up(tmax / 255)
	be := float32(math.Inf(1))
	var bp uint16
	for h := h0; h < h0+3; h++ {
		P := bfF(h)
		var c [8]byte
		var e float32
		for j, v := range t {
			c[j] = byte(min(255, float32(math.RoundToEven(float64(v/P)))))
			d := P*float32(c[j]) - v
			e += d * d
		}
		if e < be {
			be, bp, best = e, h, c
		}
	}
	return bp, best
}

// bf16Up is the least bf16 at or above f (>= 0).
func bf16Up(f float32) uint16 {
	h := uint16(math.Float32bits(f) >> 16)
	if bfF(h) < f {
		h++
	}
	return h
}

// f35Chunk8 writes rows 32 x 256 of w as a q8_0 chunk (a scale a row and 32 in-features).
func f35Chunk8(dst []byte, w []float32, stride int) {
	clear(dst[:f35Q8])
	for r := 0; r < 32; r++ {
		src := w[r*stride : r*stride+256]
		for g := 0; g < 8; g++ {
			var m float32
			for _, v := range src[32*g : 32*g+32] {
				m = max(m, float32(math.Abs(float64(v))))
			}
			d := roundBF16(m / 127)
			binary.LittleEndian.PutUint16(dst[2*(g*32+r):], bf16(d))
			for k := 0; k < 32; k++ {
				c := 32*g + k
				q := 0
				if d > 0 {
					q = max(-127, min(127, int(math.Round(float64(src[c]/d)))))
				}
				dst[512+c*32+r] = byte(int8(q))
			}
		}
	}
}

// f35Pack4 writes w (rows x cols floats) at dst as q4_k chunks, the bands two by two: band b's
// chunk c at ((b &^ 1) cols/256 + 2c + b&1) 4736.
func f35Pack4(dst []byte, w []float32, rows, cols int) { f35Pack4Imp(dst, w, rows, cols, nil) }

// f35Pack4Imp is f35Pack4 with the input columns' importance (nil: none).
func f35Pack4Imp(dst []byte, w []float32, rows, cols int, imp []float32) {
	bpr := cols / 256
	parallel(rows/32, func(b int) {
		for c := 0; c < bpr; c++ {
			o := ((b&^1)*bpr + 2*c + b&1) * f35Q4K
			var ic []float32
			if imp != nil {
				ic = imp[c*256 : c*256+256]
			}
			f35Chunk4Imp(dst[o:], w[b*32*cols+c*256:], cols, ic)
		}
	})
}

// f35Pack8 writes w (rows x cols) at dst as q8_0 chunks in band order (no reorder).
func f35Pack8(dst []byte, w []float32, rows, cols int) {
	bpr := cols / 256
	parallel(rows/32, func(b int) {
		for c := 0; c < bpr; c++ {
			f35Chunk8(dst[(b*bpr+c)*f35Q8:], w[b*32*cols+c*256:], cols)
		}
	})
}

// f35PackHead writes the LM head (rows of cols; padded past them with zero rows to whole groups of
// 128) as reorder_cpy_lm_head lays it out: band b's chunk c at (4 bpr (b >> 2) + 2 bpr ((b >> 1) & 1)
// + 2c + b&1) 4736.
func f35PackHead(dst []byte, w []float32, rows, cols int, imp []float32) {
	bpr := cols / 256
	parallel((rows+31)/32, func(b int) {
		for c := 0; c < bpr; c++ {
			o := (4*bpr*(b>>2) + 2*bpr*((b>>1)&1) + 2*c + b&1) * f35Q4K
			if 32*(b+1) > rows {
				clear(dst[o : o+f35Q4K])
				continue
			}
			var ic []float32
			if imp != nil {
				ic = imp[c*256 : c*256+256]
			}
			f35Chunk4Imp(dst[o:], w[b*32*cols+c*256:], cols, ic)
		}
	})
}

// f35UpGate is the up | gate fused rows of the MLP: slices of 512 rows, up's then gate's.
func f35UpGate(up, gate []float32, cols int) []float32 {
	out := make([]float32, 0, len(up)+len(gate))
	for r := 0; r < len(up)/cols; r += 512 {
		out = append(out, up[r*cols:(r+512)*cols]...)
		out = append(out, gate[r*cols:(r+512)*cols]...)
	}
	return out
}

// f35QGate splits an attention q_proj (each head's query then its gate, hd rows each) into every
// head's query rows and every head's gate rows.
func f35QGate(qp []float32, heads, hd, cols int) (q, gate []float32) {
	for h := 0; h < heads; h++ {
		q = append(q, qp[(2*h)*hd*cols:(2*h+1)*hd*cols]...)
		gate = append(gate, qp[(2*h+1)*hd*cols:(2*h+2)*hd*cols]...)
	}
	return
}

// putBF16s writes v at dst as bf16.
func putBF16s(dst []byte, v []float32) {
	for i, x := range v {
		binary.LittleEndian.PutUint16(dst[2*i:], bf16(x))
	}
}

func onePlusF(w []float32) []float32 {
	out := make([]float32, len(w))
	for i, x := range w {
		out[i] = x + 1
	}
	return out
}

// F35QDQ is w (rows x cols) quantized as the overlay holds it (format "q4k" or "q8") and back: a
// CPU reference of the quantization's share of the error.
func F35QDQ(w []float32, rows, cols int, format string) []float32 {
	out := make([]float32, len(w))
	parallel(rows/32, func(b int) {
		ch := make([]byte, f35Q8)
		for c := 0; c < cols/256; c++ {
			src := w[b*32*cols+c*256:]
			if format == "q8" {
				f35Chunk8(ch, src, cols)
			} else {
				f35Chunk4(ch, src, cols)
			}
			for r := 0; r < 32; r++ {
				for k := 0; k < 256; k++ {
					v := f35Deq4c(ch, r, k)
					if format == "q8" {
						v = f35Deq8c(ch, r, k)
					}
					out[(b*32+r)*cols+c*256+k] = v
				}
			}
		}
	})
	return out
}

func f35Deq4c(ch []byte, r, c int) float32 {
	g := c / 32
	S, M := bfF(binary.LittleEndian.Uint16(ch[4608+2*r:])), bfF(binary.LittleEndian.Uint16(ch[4672+2*r:]))
	q := ch[512+c*16+r/2] >> ((r & 1) * 4) & 15
	return S*float32(ch[g*32+r])*float32(q) + M*float32(ch[256+g*32+r])
}

func f35Deq8c(ch []byte, r, c int) float32 {
	return bfF(binary.LittleEndian.Uint16(ch[2*((c/32)*32+r):])) * float32(int8(ch[512+c*32+r]))
}
