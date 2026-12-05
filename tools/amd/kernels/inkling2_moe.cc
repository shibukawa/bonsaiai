//===- inkling2_moe.cc - Inkling 2's experts for one token -------*- C++ -*-===//
//
// The experts of an Inkling 2 decode step (tools/amd/iron_inkling2_ops.py's InkExpertsGU and
// InkExpertsDown) on the release's own values. A block holds 32 out-features by KT in-features:
//
//   NV (EX_Q8 unset): NVFP4 kept exactly
//     codes[2][KT][16]  e2m1 nibbles (q4nx's strips of 16 out-features, column-major, element
//                       2 i in the low half of byte i), decoded doubled: sign * max(m, 2 m - 4,
//                       4 m - 16) for the magnitude code m (0 1 2 3 4 6 8 12)
//     scales[KT/16][32] bf16: each group of 16 in-features' scale of an out-feature, the
//                       release's FP8 one times the expert's factor over 2 (the doubling)
//   Q8 (EX_Q8): the derived checkpoint's Q8 (the release's MXFP8 made int8)
//     codes[2][KT][16]  int8
//     scales[KT/32][32] bf16
//
// A group's partial sum (16 or 32 in-features) is split into two bf16 parts before its scale
// (moe_mx4.cc's reason). The gate-up's end is Inkling2LoopSoftcappedSwiGLU times the expert's
// routing weight; the down's sums the 8 experts.
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/exp_f32.h"

#ifndef EX_KT
#define EX_KT 384
#endif
#ifndef EX_XE
#define EX_XE 2304 // the x object's stride of an expert's input (down) or x's length (gate-up)
#endif

namespace {
constexpr int KT = EX_KT;
constexpr int MT = 32;
constexpr int PR = 16;
#ifdef EX_Q8
constexpr int G = 32;
#else
constexpr int G = 16;
#endif
using bf = bfloat16;
using acc_t = aie::accum<accfloat, PR>;
using f_t = aie::vector<float, PR>;

struct blk_t {
  uint8_t codes[MT * KT
#ifndef EX_Q8
                / 2
#endif
  ];
  bf scales[KT / G * MT];
};

#ifndef EX_Q8
// 8 in-features of a strip's 16 out-features (unit u), doubled e2m1, -12..12
inline aie::vector<int8_t, 8 * PR> codes_at(const blk_t *A, int u) {
  aie::vector<uint4, 8 * PR> c4 = aie::load_v<8 * PR>(reinterpret_cast<const uint4 *>(A->codes + u * 4 * PR));
  aie::vector<uint8_t, 8 * PR> c = aie::unpack(c4);
  aie::vector<int8_t, 8 * PR> m = aie::vector_cast<int8_t>(aie::bit_and(uint8_t(7), c));
  aie::vector<int8_t, 8 * PR> m2 = aie::sub(aie::upshift(m, 1), int8_t(4));
  aie::vector<int8_t, 8 * PR> m4 = aie::sub(aie::upshift(m, 2), int8_t(16));
  aie::vector<int8_t, 8 * PR> v = aie::max(m, aie::max(m2, m4));
  aie::mask<8 * PR> neg = aie::ge(c, uint8_t(8));
  return aie::select(v, aie::neg(v), neg);
}
#else
inline aie::vector<int8_t, 8 * PR> codes_at(const blk_t *A, int u) {
  return aie::load_v<8 * PR>(reinterpret_cast<const int8_t *>(A->codes + u * 8 * PR));
}
#endif

// c[0:32] += W * x[0:KT]
inline void accumulate(const blk_t *A, const bf *x, float *c) {
#ifdef EX_NOCOMPUTE
  return; // a measurement: the transfers alone
#endif
  int u = 0;
  AIE_LOOP_RANGE(MT / PR, MT / PR)
  for (int row = 0; row < MT; row += PR) {
    acc_t ca;
    ca.from_vector(aie::load_v<PR>(c + row));
    const bf *xb = x;
    AIE_LOOP_RANGE(KT / G, KT / G)
    for (int g = 0; g < KT / G; g++) {
      aie::vector<bf, PR> sc = aie::load_v<PR>(A->scales + g * MT + row);
      aie::vector<bf, 8 * PR> ab[G / 8];
#pragma clang loop unroll(full)
      for (int s = 0; s < G / 8; s++) {
        aie::vector<int8_t, 8 * PR> a = codes_at(A, u + s);
        aie::accum<accfloat, 8 * PR> af;
        af.from_vector(aie::to_float(a, 0));
        ab[s] = af.to_vector<bf>();
      }
      aie::vector<bf, G> xv = aie::load_v<G>(xb);
      acc_t t = aie::mul(ab[0].extract<PR>(0), xv.get(0));
#pragma clang loop unroll(full)
      for (int s = 0; s < G / 8; s++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) {
          if (s == 0 && k == 0)
            continue;
          t = aie::mac(t, ab[s].extract<PR>(k), xv.get(s * 8 + k));
        }
      }
      u += G / 8;
      xb += G;
      aie::vector<bf, PR> hi = t.to_vector<bf>();
      aie::vector<bf, PR> lo = aie::mac(t, hi, bf(-1.0f)).to_vector<bf>();
      ca = aie::mac(ca, hi, sc);
      ca = aie::mac(ca, lo, sc);
    }
    aie::store_v(c + row, ca.to_vector<float>());
  }
}

inline f_t bcast(float v) { return aie::broadcast<float, PR>(v); }
inline f_t expv(f_t x) { return exp_f32<PR>(acc_t(x)).to_vector<float>(); }
// cap * tanh(x / cap), tanh y = 1 - 2 / (1 + e^(2y))
inline f_t softcap(f_t x, float cap) {
  f_t e = expv(aie::mul(x, 2.0f / cap).to_vector<float>());
  f_t r = aie::inv(aie::add(e, bcast(1.0f)));
  acc_t t(bcast(cap));
  return aie::msc(t, r, bcast(2.0f * cap)).to_vector<float>();
}
} // namespace

extern "C" {

void ink_ex_zero(float *acc) {
  for (int i = 0; i < MT; i += PR)
    aie::store_v(acc + i, aie::zeros<float, PR>());
}

// acc += the block times x[KT kb ..]
void ink_ex_block(const uint8_t *block, const bf *x, float *acc, int32_t kb) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  accumulate(reinterpret_cast<const blk_t *>(block), x + KT * kb, acc);
}

// the same, x at expert e's input (EX_XE apart)
void ink_ex_block_e(const uint8_t *block, const bf *x, float *acc, int32_t e, int32_t kb) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  accumulate(reinterpret_cast<const blk_t *>(block), x + EX_XE * e + KT * kb, acc);
}

// y = gcap tanh(g / gcap) sigmoid(g) ucap tanh(u / ucap) w[e], w the routing weights at EX_XE
// past x's start
void ink_ex_glu(const float *g, const float *u, const bf *x, int32_t e, bf *y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const float w = (float)x[EX_XE + e];
  for (int i = 0; i < MT; i += PR) {
    f_t gv = aie::load_v<PR>(g + i), uv = aie::load_v<PR>(u + i);
    f_t sg = aie::inv(aie::add(expv(aie::mul(gv, -1.0f).to_vector<float>()), bcast(1.0f)));
    f_t a = aie::mul(softcap(gv, EX_GCAP), sg).to_vector<float>();
    f_t b = aie::mul(softcap(uv, EX_UCAP), w).to_vector<float>();
    aie::store_v(y + i, aie::mul(a, b).to_vector<bf>());
  }
}

// y = acc, then acc back to zero
void ink_ex_end(float *acc, bf *y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < MT; i += PR) {
    aie::store_v(y + i, acc_t(aie::load_v<PR>(acc + i)).to_vector<bf>());
    aie::store_v(acc + i, aie::zeros<float, PR>());
  }
}

} // extern "C"

#ifdef EX_OGATE
// x = o sigmoid(g) in place: the object holds o (EX_XE), then g (EX_XE) (InkGemv's gated input,
// the attention's output gate before o_proj)
extern "C" void ink_ex_ogate(bf *x) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < EX_XE; i += PR) {
    f_t o = acc_t(aie::load_v<PR>(x + i)).to_vector<float>();
    f_t g = acc_t(aie::load_v<PR>(x + EX_XE + i)).to_vector<float>();
    f_t s = aie::inv(aie::add(expv(aie::mul(g, -1.0f).to_vector<float>()), bcast(1.0f)));
    aie::store_v(x + i, aie::mul(o, s).to_vector<bf>());
  }
}
#endif
