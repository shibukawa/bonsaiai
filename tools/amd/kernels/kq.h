//===- kq.h - 2- and 3-bit K-quant blocks on the NPU ----------------*- C++ -*-===//
//
// q2k and q3k's block and its accumulation (kq_mv.cc's GEMV, moe_mv.cc's experts): the format in
// kq_mv.cc's header. KQ_BITS is 2 or 3.
//===----------------------------------------------------------------------===//
#pragma once

#include "utils.h"

#include <stdint.h>

#ifndef KQ_BITS
#error "kq.h needs -DKQ_BITS (2 or 3)"
#endif

namespace kq {
constexpr int BITS = KQ_BITS;
constexpr int KT = 256;
constexpr int MT = 32;
constexpr int PR = 16;            // out-features a strip
constexpr int UNITS = KT / 8;     // units of a strip
constexpr int TOP = (1 << BITS) - 1;
static_assert(BITS == 2 || BITS == 3, "2 or 3 bits");

struct kq_block {
  bf16 d[MT];
  uint8_t k[KT / 16 * MT / 2];
  uint8_t lo[MT / PR * UNITS * 32];
#if KQ_BITS == 3
  uint8_t hi[MT / PR * UNITS * 16];
#endif
};
static_assert(sizeof(kq_block) == (BITS == 2 ? 2368 : 3392), "the block's bytes");

// The levels of unit `unit` (8 in-features of a strip's 16 out-features: 128, [k][m]) as bf16
// (2 q - TOP): the low 2 bits of the codes q from 32 bytes (byte j: codes j, j + 32, j + 64, j + 96), the high bit
// (3 bits) from a 128-bit mask (bit p: code p's), selected in.
inline aie::vector<bf16, 8 * PR> kq_codes(const kq_block *A, int unit) {
  const aie::vector<uint8_t, 32> b = aie::load_v<32>(A->lo + unit * 32);
  const aie::vector<uint8_t, 32> three = aie::broadcast<uint8_t, 32>(3);
  aie::vector<uint8_t, 128> q = aie::concat(aie::bit_and(b, three), aie::bit_and(aie::downshift(b, 2), three),
                                            aie::bit_and(aie::downshift(b, 4), three), aie::downshift(b, 6));
#if KQ_BITS == 3
  const uint32_t *w = reinterpret_cast<const uint32_t *>(A->hi + unit * 16);
  const aie::mask<128> m = aie::mask<128>::from_uint32(w[0], w[1], w[2], w[3]);
  q = aie::select(q, aie::add(q, aie::broadcast<uint8_t, 128>(4)), m);
#endif
  // the levels 2 q - TOP, exact in int8
  aie::vector<int8_t, 128> qi = q.template cast_to<int8_t>();
  aie::vector<int8_t, 128> lv = aie::sub(aie::add(qi, qi), aie::broadcast<int8_t, 128>(TOP));
  return aie::to_float<bf16>(lv, 0);
}

// c[0:MT] += dequantize(A) * B[0:KT]: each sub block's 16 columns' levels times B summed (exact:
// a level is exact in bf16), times the sub block's scales d k.
// The block's sub block scales d k, [g][m] (kq_accumulate's; off the stack, a core's is 1 KiB).
alignas(64) inline bf16 kq_scales[KT / 16 * MT];

inline void kq_accumulate(const kq_block *A, const bf16 *B, float *c) {
  {
    aie::accum<accfloat, MT> dacc;
    dacc.from_vector(aie::load_v<MT>(A->d));
    const aie::vector<bf16, MT> d = dacc.template to_vector<bf16>();
    AIE_LOOP_RANGE(KT / 16, KT / 16)
    for (int g = 0; g < KT / 16; g++) {
      // a sub block's k of the 32 out-features: 16 bytes of nibbles (a uint4 pointer steps by bytes,
      // as q4nx.h's)
      const aie::vector<uint4, MT> kn = aie::load_v<MT>(reinterpret_cast<const uint4 *>(A->k + g * MT / 2));
      aie::store_v(kq_scales + g * MT, aie::mul(d, aie::to_float<bf16>(kn, 0)).template to_vector<bf16>());
    }
  }
  AIE_LOOP_RANGE(MT / PR, MT / PR)
  for (int s = 0; s < MT / PR; s++) {
    aie::accum<accfloat, PR> c_accum;
    c_accum.from_vector(aie::load_v<PR>(c + s * PR));
    AIE_LOOP_RANGE(KT / 16, KT / 16)
    for (int g = 0; g < KT / 16; g++) {
      const aie::vector<bf16, 16> b_col = aie::load_v<16>(B + 16 * g);
      const aie::vector<bf16, PR> scale = aie::load_v<PR>(kq_scales + g * MT + s * PR);
      const int unit = s * UNITS + 2 * g;
      aie::vector<bf16, 8 * PR> a0 = kq_codes(A, unit), a1 = kq_codes(A, unit + 1);
      aie::accum<accfloat, PR> t = aie::mul(a0.extract<PR>(0), b_col.get(0));
#pragma clang loop unroll(full)
      for (int cc = 1; cc < 8; cc++)
        t = aie::mac(t, a0.extract<PR>(cc), b_col.get(cc));
#pragma clang loop unroll(full)
      for (int cc = 0; cc < 8; cc++)
        t = aie::mac(t, a1.extract<PR>(cc), b_col.get(8 + cc));
      // t narrowed once to bf16, as q4nx_accumulate's (its rounding far under 2 and 3 bits' error)
      c_accum = aie::mac(c_accum, t.template to_vector<bf16>(), scale);
    }
    aie::store_v(c + s * PR, c_accum.template to_vector<float>());
  }
}

// The sub block scales d k of strip s's 16 out-features at sub block g.
inline aie::vector<bf16, PR> kq_scale(const kq_block *A, int s, int g) {
  aie::accum<accfloat, PR> dacc;
  dacc.from_vector(aie::load_v<PR>(A->d + s * PR));
  const aie::vector<uint4, MT> kn = aie::load_v<MT>(reinterpret_cast<const uint4 *>(A->k + g * MT / 2));
  const aie::vector<bf16, PR> kv = aie::to_float<bf16>(kn, 0).template extract<PR>(s);
  return aie::mul(dacc.template to_vector<bf16>(), kv).template to_vector<bf16>();
}

// Strip s of the block (out-features 16 s .. 16 s + 15) for R rows (moe_rows.cc's down):
// c[i][16 s ..] += the strip times B[i][0:256], each sub block's sum times its scales.
template <int R>
inline void kq_strip(const kq_block *A, int s, const bf16 *const *B, float *const *c) {
  aie::accum<accfloat, PR> acc[R];
#pragma clang loop unroll(full)
  for (int i = 0; i < R; i++)
    acc[i].from_vector(aie::load_v<PR>(c[i] + s * PR));
  AIE_LOOP_RANGE(KT / 16, KT / 16)
  for (int g = 0; g < KT / 16; g++) {
    const aie::vector<bf16, PR> scale = kq_scale(A, s, g);
    const int unit = s * UNITS + 2 * g;
    aie::vector<bf16, 8 * PR> a0 = kq_codes(A, unit), a1 = kq_codes(A, unit + 1);
#pragma clang loop unroll(full)
    for (int i = 0; i < R; i++) {
      const aie::vector<bf16, 16> b = aie::load_v<16>(B[i] + 16 * g);
      aie::accum<accfloat, PR> t = aie::mul(a0.extract<PR>(0), b.get(0));
#pragma clang loop unroll(full)
      for (int cc = 1; cc < 8; cc++)
        t = aie::mac(t, a0.extract<PR>(cc), b.get(cc));
#pragma clang loop unroll(full)
      for (int cc = 0; cc < 8; cc++)
        t = aie::mac(t, a1.extract<PR>(cc), b.get(8 + cc));
      acc[i] = aie::mac(acc[i], t.template to_vector<bf16>(), scale);
    }
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < R; i++)
    aie::store_v(c[i] + s * PR, acc[i].template to_vector<float>());
}

// Strip s's unit u (8 in-features) as weights: its levels times their sub block's scales, rounded
// once to bf16, [k][16 m] (moe_rows.cc's tiles on the matrix unit).
inline aie::vector<bf16, 8 * PR> kq_weights(const kq_block *A, int s, int u) {
  const aie::vector<bf16, PR> sc = kq_scale(A, s, u / 2);
  const aie::vector<bf16, 2 * PR> s2 = aie::concat(sc, sc);
  const aie::vector<bf16, 4 * PR> s4 = aie::concat(s2, s2);
  const aie::vector<bf16, 8 * PR> s8 = aie::concat(s4, s4);
  return aie::mul(kq_codes(A, s * UNITS + u), s8).template to_vector<bf16>();
}
} // namespace kq
