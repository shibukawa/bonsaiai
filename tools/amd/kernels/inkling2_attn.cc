//===- inkling2_attn.cc - Inkling 2's attention of one token -*- C++ -*-===//
//
// A decode step's attention of one key-value group (iron_inkling2_ops.py's InkAttention): the
// group's AT_R query heads of AT_D over the keys a call reads from the cache, with each head's
// relative position bias and its sink (Inkling2LoopSlidingAttention / FullAttention with
// eager_attention_forward's sinks).
//
// The core's query object: q (AT_R x AT_D, clipped and scaled), the heads' relative logits
// (AT_R x AT_E: the bias of a key at distance d < AT_E is rel[d], 0 further), the sinks (8,
// the first AT_R the group's). The keys and values come in objects of AT_TOK rows of AT_D,
// the call's first key first: key j of the call is at distance base - j, base = nvalid - 1, and
// keys past base (the last object's rest) are left out. Online softmax in float32 (m, l, acc),
// the sink added at the end as one more logit of a zero value.
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/exp_f32.h"
#include "common/scalar_f32.h"

#ifndef AT_D
#define AT_D 128
#endif
#ifndef AT_R
#define AT_R 3
#endif
#ifndef AT_TOK
#define AT_TOK 64
#endif
#ifndef AT_E
#define AT_E 1024
#endif

namespace {
constexpr int D = AT_D, R = AT_R, TOK = AT_TOK, E = AT_E;
constexpr int L = 16;
using f_t = aie::vector<float, L>;
using acc_t = aie::accum<accfloat, L>;
static_assert(D % 32 == 0 && TOK % L == 0, "whole vectors");

struct State {
  float m[L];       // each head's running max (lanes past R unused)
  float l[L];       // and sum
  float p[R][TOK];  // the chunk's probabilities (exp(s - m))
  float acc[R][D];  // the values' weighted sum
  int32_t base;     // nvalid - 1
  int32_t pad[15];
};

inline f_t bcast(float v) { return aie::broadcast<float, L>(v); }
inline f_t expv(f_t x) { return exp_f32<L>(acc_t(x)).to_vector<float>(); }
inline float exps(float x) { return expv(bcast(x))[0]; }
// a + b through the accumulator: a float vector add (which a loop of scalar adds vectorizes
// into) is no instruction Peano legalizes
inline float fadd(float a, float b) { return aie::add(acc_t(bcast(a)), bcast(b)).to_vector<float>()[0]; }
} // namespace

extern "C" {

void ink_attn_init(const bfloat16 *restrict q, float *restrict st_, int32_t nvalid) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  State *st = reinterpret_cast<State *>(st_);
  for (int h = 0; h < L; h++) {
    st->m[h] = -1e30f;
    st->l[h] = 0.0f;
  }
  for (int h = 0; h < R; h++)
    for (int d = 0; d < D; d += L)
      aie::store_v(st->acc[h] + d, aie::zeros<float, L>());
  st->base = nvalid - 1;
}

// The chunk c's keys k (TOK rows of a key and a value of D: the keys'): scores, the running max and sum, the accumulators
// rescaled, the probabilities kept for ink_attn_values.
void ink_attn_keys(const bfloat16 *restrict k, const bfloat16 *restrict q, float *restrict st_, int32_t c) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  State *st = reinterpret_cast<State *>(st_);
  const float scale = 1.0f / __builtin_sqrtf((float)D);
  const bfloat16 *rel = q + R * D;
  const int32_t first = c * TOK;
  alignas(64) float s[TOK];
  for (int h = 0; h < R; h++) {
    const bfloat16 *qh = q + h * D;
    for (int t = 0; t < TOK; t++) {
      const int32_t j = first + t;
      if (j > st->base) {
        s[t] = -1e30f;
        continue;
      }
      aie::accum<accfloat, 32> a = aie::zeros<accfloat, 32>();
      for (int d = 0; d < D; d += 32)
        a = aie::mac(a, aie::load_v<32>(qh + d), aie::load_v<32>(k + t * 2 * D + d));
      const int32_t dist = st->base - j;
      const float bias = dist < E ? (float)rel[h * E + dist] : 0.0f;
      s[t] = fadd(scalar_mul(aie::reduce_add(a.to_vector<float>()), scale), bias);
    }
    f_t mx = aie::load_v<L>(s);
    for (int t = L; t < TOK; t += L)
      mx = aie::max(mx, aie::load_v<L>(s + t));
    const float mc = aie::reduce_max(mx);
    const float mo = st->m[h];
    const float mn = mc > mo ? mc : mo;
    const float alpha = exps(mo - mn);
    acc_t sum = aie::zeros<accfloat, L>();
    for (int t = 0; t < TOK; t += L) {
      f_t e = expv(aie::sub(aie::load_v<L>(s + t), bcast(mn)));
      aie::store_v(st->p[h] + t, e);
      sum = aie::add(sum, e);
    }
    st->l[h] = fadd(scalar_mul(st->l[h], alpha), aie::reduce_add(sum.to_vector<float>()));
    st->m[h] = mn;
    for (int d = 0; d < D; d += L)
      aie::store_v(st->acc[h] + d, aie::mul(aie::load_v<L>(st->acc[h] + d), alpha).to_vector<float>());
  }
}

// The chunk's values (the same object: each row's second D) into the accumulators.
void ink_attn_values(const bfloat16 *restrict v, float *restrict st_) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  State *st = reinterpret_cast<State *>(st_);
  for (int h = 0; h < R; h++) {
    for (int d = 0; d < D; d += L) {
      acc_t a(aie::load_v<L>(st->acc[h] + d));
      for (int t = 0; t < TOK; t++) {
        acc_t vt(aie::load_v<L>(v + t * 2 * D + D + d));
        a = aie::mac(a, vt.to_vector<float>(), bcast(st->p[h][t]));
      }
      aie::store_v(st->acc[h] + d, a.to_vector<float>());
    }
  }
}

// y = acc / (l + the sink's share), rescaled to the max with the sink.
void ink_attn_end(const bfloat16 *restrict q, float *restrict st_, bfloat16 *restrict y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  State *st = reinterpret_cast<State *>(st_);
  const bfloat16 *sinks = q + R * D + R * E;
  for (int h = 0; h < R; h++) {
    const float sk = (float)sinks[h];
    const float m = st->m[h];
    const float mf = sk > m ? sk : m;
    const float a = exps(m - mf);
    const float z = fadd(scalar_mul(st->l[h], a), exps(sk - mf));
    const float f = scalar_mul(a, aie::inv(bcast(z))[0]);
    for (int d = 0; d < D; d += L)
      aie::store_v(y + h * D + d, acc_t(aie::mul(aie::load_v<L>(st->acc[h] + d), f)).to_vector<bfloat16>());
  }
}

} // extern "C"
