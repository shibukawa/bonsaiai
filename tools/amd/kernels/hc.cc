//===- hc.cc - Qwen4's gated residual and n-gram gate ------------*- C++ -*-===//
//
// Qwen4's residual is HC_N streams of the hidden size (tools/amd/iron_qwen4.py, iron_hc.py). A core
// takes a part of a row: HC_S channels of each stream (the streams' parts one after another), and
// for the gates the row's HC_G values (the first HC_N used). Float32 inside, each output rounded
// once to bf16, nearest even (the cores start in floor mode, docs/design/amd.md).
//
//   hc_mix    the streams mixed into one: sum_k sigmoid(u_k) hn_k / HC_N (Qwen4MoeTextGatedResidual's
//             mix, u the gate's logits, hn the normed streams)
//   hc_scale  a row times each stream's weight, one part a stream: w_k o. The weight is 2 sigmoid(g_k)
//             (the gated residual's injection, its 1/HC_N in the weight's rows), or with HC_RAW g_k
//             itself (the n-gram gate's)
//   hc_norm   (HC_D, HC_EPS: a core a stream) a stream's row RMS-normed, times its weight
//   hc_inject_norm (HC_D, HC_EPS, HC_K: a decode step's row, a core a stream) hc_scale's injection
//             into the stream, then hc_norm of the result: both out
//   ple_gate  (HC_D, a whole row of each stream) the n-gram embedding's gate of each stream:
//             sigmoid(sign(s) sqrt(max(|s|, 1e-6))), s = key_k . q_k / sqrt(HC_D)
//===----------------------------------------------------------------------===//
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "common/exp_f32.h"
#include "common/f32_split.h"
#include "common/scalar_f32.h"

#ifndef HC_S
#define HC_S 256
#endif
#ifndef HC_N
#define HC_N 4
#endif
#ifndef HC_G
#define HC_G 64
#endif

namespace {
constexpr int HS = HC_S, HN = HC_N, HG = HC_G, VL = 16;
static_assert(HS % VL == 0 && HG % VL == 0 && HN <= VL, "hc: whole vectors, the streams in a vector");
using acc_t = aie::accum<accfloat, VL>;
using bf_t = aie::vector<bfloat16, VL>;
using fv_t = aie::vector<float, VL>;

// sigmoid of the accumulator's lanes: 1 / (1 + exp(-x)), x given negated
inline __attribute__((always_inline)) fv_t sigmoid_neg(acc_t neg) {
  const acc_t e = exp_f32<VL>(neg);
  const fv_t d = aie::add(e, acc_t(aie::broadcast<float, VL>(1.0f))).to_vector<float>();
  return aie::inv(d);
}

inline __attribute__((always_inline)) fv_t sigmoid_bf(bf_t x) {
  return sigmoid_neg(acc_t(aie::mul(x, aie::broadcast<bfloat16, VL>(-1.0f))));
}
} // namespace

extern "C" {

// u, hn: HC_N parts of HC_S (the streams'); out: HC_S.
void hc_mix(const bfloat16 *restrict u, const bfloat16 *restrict hn, bfloat16 *restrict out) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < HS; i += VL) {
    acc_t acc = aie::zeros<accfloat, VL>();
    for (int k = 0; k < HN; k++) {
      const bf_t h = aie::load_v<VL>(hn + k * HS + i);
      const Limbs<VL> s = bf16_limbs(acc_t(sigmoid_bf(aie::load_v<VL>(u + k * HS + i))));
      acc = aie::mac(aie::mac(aie::mac(acc, s.lo, h), s.mid, h), s.hi, h);
    }
    aie::store_v(out + i, aie::mul(acc.to_vector<float>(), aie::broadcast<float, VL>(1.0f / HN))
                              .to_vector<bfloat16>());
  }
  aie::set_rounding(saved);
}

// o: HC_S; g: HC_G (the first HC_N the weights' logits, or with HC_RAW the weights); out: HC_N
// parts of HC_S.
void hc_scale(const bfloat16 *restrict o, const bfloat16 *restrict g, bfloat16 *restrict out) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  alignas(64) float w[VL];
#ifdef HC_RAW
  aie::store_v(w, acc_t(aie::load_v<VL>(g)).to_vector<float>());
#else
  aie::store_v(w, aie::mul(sigmoid_bf(aie::load_v<VL>(g)), aie::broadcast<float, VL>(2.0f))
                      .to_vector<float>());
#endif
  for (int k = 0; k < HN; k++) {
    const Limbs<VL> wl = bf16_limbs(acc_t(aie::broadcast<float, VL>(w[k])));
    for (int i = 0; i < HS; i += VL)
      aie::store_v(out + k * HS + i, mul_limbs(wl, aie::load_v<VL>(o + i)).to_vector<bfloat16>());
  }
  aie::set_rounding(saved);
}

#ifdef HC_EPS
// x: a stream's row (HC_D); w: its norm's weight (1 + the checkpoint's); y: x / rms(x) w, the
// product x / rms(x) in three limbs, then times w, rounded once (sandwich_add.cc's).
void hc_norm(const bfloat16 *restrict x, const bfloat16 *restrict w, bfloat16 *restrict y) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  aie::accum<accfloat, 32> sq = aie::zeros<accfloat, 32>();
  for (int i = 0; i < HC_D; i += 32) {
    const aie::vector<bfloat16, 32> v = aie::load_v<32>(x + i);
    sq = aie::mac_square(sq, v);
  }
  const float ms = scalar_mul(aie::reduce_add(sq.to_vector<float>()), 1.0f / HC_D);
  const Limbs<VL> sl = bf16_limbs(acc_t(aie::broadcast<float, VL>(scalar_invsqrt(ms + HC_EPS))));
  for (int i = 0; i < HC_D; i += VL) {
    const Limbs<VL> p = bf16_limbs(mul_limbs(sl, aie::load_v<VL>(x + i)));
    aie::store_v(y + i, mul_limbs(p, aie::load_v<VL>(w + i)).to_vector<bfloat16>());
  }
  aie::set_rounding(saved);
}
#endif

#if defined(HC_D) && defined(HC_EPS) && defined(HC_K)
// A decode step's injection and the next norm of stream HC_K as one call (a core a stream):
// h = res + 2 sigmoid(g_K) o, rounded to bf16, then hn = h / rms(h) w as hc_norm. rg: the stream's
// residual (HC_D) then its next norm's weight (HC_D); og: the block's output o (HC_D) then the
// gates' logits (HC_G). Its symbol is hc_inject_normK (HC_FN): a kernel a stream's core.
void HC_FN(const bfloat16 *restrict rg, const bfloat16 *restrict og, bfloat16 *restrict h,
                    bfloat16 *restrict hn) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *res = rg, *w = rg + HC_D, *o = og, *g = og + HC_D;
  alignas(64) float wk[VL];
  aie::store_v(wk, aie::mul(sigmoid_bf(aie::load_v<VL>(g)), aie::broadcast<float, VL>(2.0f))
                       .to_vector<float>());
  const Limbs<VL> wl = bf16_limbs(acc_t(aie::broadcast<float, VL>(wk[HC_K])));
  const bf_t one = aie::broadcast<bfloat16, VL>(1.0f);
  acc_t sq = aie::zeros<accfloat, VL>();
  for (int i = 0; i < HC_D; i += VL) {
    const bf_t v = aie::mac(mul_limbs(wl, aie::load_v<VL>(o + i)), aie::load_v<VL>(res + i), one)
                       .to_vector<bfloat16>();
    aie::store_v(h + i, v);
    sq = aie::mac(sq, v, v);
  }
  const float ms = scalar_mul(aie::reduce_add(sq.to_vector<float>()), 1.0f / HC_D);
  const Limbs<VL> sl = bf16_limbs(acc_t(aie::broadcast<float, VL>(scalar_invsqrt(ms + HC_EPS))));
  for (int i = 0; i < HC_D; i += VL) {
    const Limbs<VL> p = bf16_limbs(mul_limbs(sl, aie::load_v<VL>(h + i)));
    aie::store_v(hn + i, mul_limbs(p, aie::load_v<VL>(w + i)).to_vector<bfloat16>());
  }
  aie::set_rounding(saved);
}
#endif

#if defined(HC_D) && defined(HC_EPS) && defined(HC_XN)
// The injection and norm of stream k (a runtime value) into a whole row of the HC_N streams' norms
// (x, HC_N HC_D: a GEMV's input), for HcInjectGEMV's cores, each of which makes the row itself. a:
// the stream's residual, its next norm's weight, the block's output o (HC_D each), then the gates'
// logits (HC_G); h: the stream's h; hn_k at x + k HC_D. As HC_FN's, rounded alike.
void hc_inject_norm_at(const bfloat16 *restrict a, bfloat16 *restrict h, bfloat16 *restrict x, int32_t k) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *res = a, *w = a + HC_D, *o = a + 2 * HC_D, *g = a + 3 * HC_D;
  bfloat16 *hn = x + k * HC_D;
  alignas(64) float wk[VL];
  aie::store_v(wk, aie::mul(sigmoid_bf(aie::load_v<VL>(g)), aie::broadcast<float, VL>(2.0f))
                       .to_vector<float>());
  const Limbs<VL> wl = bf16_limbs(acc_t(aie::broadcast<float, VL>(wk[k])));
  const bf_t one = aie::broadcast<bfloat16, VL>(1.0f);
  acc_t sq = aie::zeros<accfloat, VL>();
  for (int i = 0; i < HC_D; i += VL) {
    const bf_t v = aie::mac(mul_limbs(wl, aie::load_v<VL>(o + i)), aie::load_v<VL>(res + i), one)
                       .to_vector<bfloat16>();
    aie::store_v(h + i, v);
    sq = aie::mac(sq, v, v);
  }
  const float ms = scalar_mul(aie::reduce_add(sq.to_vector<float>()), 1.0f / HC_D);
  const Limbs<VL> sl = bf16_limbs(acc_t(aie::broadcast<float, VL>(scalar_invsqrt(ms + HC_EPS))));
  for (int i = 0; i < HC_D; i += VL) {
    const Limbs<VL> p = bf16_limbs(mul_limbs(sl, aie::load_v<VL>(h + i)));
    aie::store_v(hn + i, mul_limbs(p, aie::load_v<VL>(w + i)).to_vector<bfloat16>());
  }
  aie::set_rounding(saved);
}

// Stream k's part of x (HC_D) into out.
void hc_copy_at(const bfloat16 *restrict x, bfloat16 *restrict out, int32_t k) {
  for (int i = 0; i < HC_D; i += 32)
    aie::store_v(out + i, aie::load_v<32>(x + k * HC_D + i));
}
#endif

#ifdef HC_KIN
// A decode step's mixing gate after its down projection, a column's part (iron_hc's HcUpMix): x is
// the down projection's output a (HC_KIN) then the column's normed streams hn (HC_N parts of HC_S);
// the up projection's rows are permuted so that the column's column blocks of 64 are stream
// cb / (HC_S / 64)'s channels (cb % (HC_S / 64)) * 64 on, which q8_mv's calls give one at a time.
//   hc_upmix_silu   xs = silu(a): the up projection's input (silu_f32.cc's: float32, rounded once)
//   hc_upmix_block  m += sigmoid(u) hn of column block cb (u: its 64 outputs)
//   hc_upmix_end    out = m / HC_N, rounded once; m zeroed
void hc_upmix_silu(const bfloat16 *restrict x, bfloat16 *restrict xs, float *restrict m) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < HC_KIN; i += VL) {
    const bf_t v = aie::load_v<VL>(x + i);
    const Limbs<VL> s = bf16_limbs(acc_t(sigmoid_bf(v)));
    aie::store_v(xs + i, mul_limbs(s, v).to_vector<bfloat16>());
  }
  for (int i = 0; i < HS; i += VL)
    aie::store_v(m + i, aie::zeros<float, VL>());
  aie::set_rounding(saved);
}

void hc_upmix_block(const bfloat16 *restrict u, const bfloat16 *restrict x, float *restrict m,
                    int32_t cb) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  constexpr int per = HS / 64;
  const int s = cb / per, off = (cb % per) * 64;
  const bfloat16 *hn = x + HC_KIN + s * HS + off;
  for (int i = 0; i < 64; i += VL) {
    const bf_t h = aie::load_v<VL>(hn + i);
    const Limbs<VL> g = bf16_limbs(acc_t(sigmoid_bf(aie::load_v<VL>(u + i))));
    const acc_t prev(aie::load_v<VL>(m + off + i));
    aie::store_v(m + off + i, aie::mac(aie::mac(aie::mac(prev, g.lo, h), g.mid, h), g.hi, h).to_vector<float>());
  }
  aie::set_rounding(saved);
}

void hc_upmix_end(float *restrict m, bfloat16 *restrict out) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < HS; i += VL) {
    aie::store_v(out + i, aie::mul(aie::load_v<VL>(m + i), aie::broadcast<float, VL>(1.0f / HN))
                              .to_vector<bfloat16>());
    aie::store_v(m + i, aie::zeros<float, VL>());
  }
  aie::set_rounding(saved);
}
#endif

#if defined(HC_D) && defined(HC_RSQRT_D)
// key, q: HC_N streams of HC_D (normed, with their weights); out: HC_G, the first HC_N the gates,
// the rest zeros.
void ple_gate(const bfloat16 *restrict key, const bfloat16 *restrict q, bfloat16 *restrict out) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  alignas(64) float s[VL];
  for (int k = 0; k < VL; k++)
    s[k] = 0.0f;
  for (int k = 0; k < HN; k++) {
    aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
    for (int i = 0; i < HC_D; i += 32)
      acc = aie::mac(acc, aie::load_v<32>(key + k * HC_D + i), aie::load_v<32>(q + k * HC_D + i));
    const float g = scalar_mul(aie::reduce_add(acc.to_vector<float>()), HC_RSQRT_D);
    const uint32_t bits = __builtin_bit_cast(uint32_t, g);
    float a = __builtin_bit_cast(float, bits & 0x7fffffffu);
    if (a < 1e-6f)
      a = 1e-6f;
    const float r = scalar_mul(a, scalar_invsqrt(a)); // sqrt(a)
    s[k] = __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, r) | (bits & 0x80000000u));
  }
  const fv_t sig = sigmoid_neg(acc_t(aie::mul(aie::load_v<VL>(s), aie::broadcast<float, VL>(-1.0f))));
  alignas(64) float t[VL];
  aie::store_v(t, sig);
  for (int k = HN; k < VL; k++)
    t[k] = 0.0f;
  aie::store_v(out, acc_t(aie::load_v<VL>(t)).to_vector<bfloat16>());
  for (int i = VL; i < HG; i += VL)
    aie::store_v(out + i, aie::zeros<bfloat16, VL>());
  aie::set_rounding(saved);
}
#endif

} // extern "C"
