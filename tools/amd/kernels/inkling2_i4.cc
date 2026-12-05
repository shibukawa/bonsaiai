//===- inkling2_i4.cc - a projection of one token on int4 weights -*- C++ -*-===//
//
// InkGemv's I4 form (tools/amd/iron_inkling2_ops.py): a block holds 32 out-features by I4_KT
// in-features,
//
//   codes[I4_KT/16][2][16][16]  int4: each group of 16 in-features, its two strips of 16
//                               out-features, a 16 x 16 tile row-major by in-feature (element
//                               2 i in the low half of byte i), -7..7
//   scales[I4_KT/16][32]        bf16: each group's scale of an out-feature
//
// x is quantized once a call (ink_i4_x) to int8 by groups of 16 (its scale amax / 127), and a
// group's products with a strip are one int8 x int4 matrix instruction (mac_4x16_16x16: x the
// first of A's four rows), its int32 sums turned to float and times the weights' scales and x's
// scale (ink_i4_block). Float32 sums, the output rounded once to bf16 (ink_i4_end).
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/scalar_f32.h"

#ifndef I4_KT
#define I4_KT 384
#endif
#ifndef I4_K
#error "inkling2_i4.cc needs -DI4_K (x's in-features)"
#endif

namespace {
constexpr int KT = I4_KT, K = I4_K, MT = 32, G = 16;
static_assert(KT % G == 0 && K % KT == 0, "whole groups and blocks");
using MM = aie::mmul<4, 16, 16, int8, int4>;
using f_t = aie::vector<float, 16>;
using acc_t = aie::accum<accfloat, 16>;

struct blk_t {
  uint8_t codes[KT / G][2][G * 16 / 2];
  bfloat16 scales[KT / G][MT];
};

// x quantized: int8 codes and each group's scale
struct xq_t {
  int8_t q[K];
  float s[K / G];
};
} // namespace

extern "C" {

// x (bf16, K) to its int8 groups (xq: K int8, then K / 16 float scales)
void ink_i4_x(const bfloat16 *restrict x, int8_t *restrict xq_) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  xq_t *xq = reinterpret_cast<xq_t *>(xq_);
  for (int g = 0; g < K / G; g++) {
    f_t v = acc_t(aie::load_v<16>(x + g * G)).to_vector<float>();
    float m = aie::reduce_max(aie::abs(v));
    float s = m > 0.0f ? scalar_mul(m, 1.0f / 127.0f) : 1.0f;
    xq->s[g] = s;
    f_t r = aie::mul(v, aie::inv(aie::broadcast<float, 16>(s))).to_vector<float>();
    aie::vector<int16_t, 16> qi = aie::to_fixed<int16_t>(r, 0);
    aie::store_v(xq->q + g * G, qi.pack<int8_t>());
  }
}

void ink_i4_zero(float *acc) {
  for (int i = 0; i < MT; i += 16)
    aie::store_v(acc + i, aie::zeros<float, 16>());
}

// acc[0:32] += the block times x's k-block kb
void ink_i4_block(const uint8_t *restrict block, const int8_t *restrict xq_, float *restrict acc, int32_t kb) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const blk_t *A = reinterpret_cast<const blk_t *>(block);
  const xq_t *xq = reinterpret_cast<const xq_t *>(xq_);
  acc_t c0(aie::load_v<16>(acc)), c1(aie::load_v<16>(acc + 16));
  const int g0 = kb * (KT / G);
  for (int g = 0; g < KT / G; g++) {
    aie::vector<int8_t, 64> a = aie::zeros<int8_t, 64>();
    a.insert(0, aie::load_v<16>(xq->q + (g0 + g) * G));
    const float sx = xq->s[g0 + g];
    for (int strip = 0; strip < 2; strip++) {
      MM m;
      aie::vector<int4, 256> b = aie::load_v<256>(reinterpret_cast<const int4 *>(A->codes[g][strip]));
      m.mul(a, b);
      aie::vector<int32_t, 16> s32 = m.to_vector<int32_t>().extract<16>(0);
      f_t f = aie::to_float(s32, 0);
      f_t sc = aie::mul(acc_t(aie::load_v<16>(A->scales[g] + 16 * strip)).to_vector<float>(), sx).to_vector<float>();
      if (strip == 0)
        c0 = aie::mac(c0, f, sc);
      else
        c1 = aie::mac(c1, f, sc);
    }
  }
  aie::store_v(acc, c0.to_vector<float>());
  aie::store_v(acc + 16, c1.to_vector<float>());
}

// y = acc rounded to bf16
void ink_i4_end(const float *restrict acc, bfloat16 *restrict y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < MT; i += 16)
    aie::store_v(y + i, acc_t(aie::load_v<16>(acc + i)).to_vector<bfloat16>());
}

} // extern "C"
