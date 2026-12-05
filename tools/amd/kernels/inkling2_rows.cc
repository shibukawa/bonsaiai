//===- inkling2_rows.cc - Inkling 2's small per-token operations -*- C++ -*-===//
//
// The parts of an Inkling 2 layer (tools/amd/iron_inkling2.py) that are neither projections,
// the attention nor the experts, each one call on one packed object of a core: its inputs side
// by side in ``in`` and its outputs side by side in ``out`` (iron_inkling2_ops.py's PackedOp,
// which fills and drains them). Sizes are compile-time (-D); the reference of each is in
// tools/amd/inkling2_ref.py. Float32 inside, every output rounded once to bf16, to nearest even
// (a core starts in floor mode).
//
//   ink_attnres   IR_K states (rows of IR_D), IR_N queries -> IR_N outputs: each state RMS
//                 normed (no weight, eps 1e-6), softmax over the states of q . s / sqrt(D),
//                 the weighted sum of the normed states (Inkling2LoopBlockAttentionResidual)
//   ink_heads     IR_R rows of IR_D, times a scale (IR_SCALE: rows of the same shape after
//                 them), then each row L2 clipped to IR_THR (IR_MODE 0) or RMS normed
//                 (IR_MODE 1, eps IR_EPS)
//   ink_norm2     two rows of IR_D, each RMS normed without a weight (eps IR_EPS): a message
//                 gate's input
//   ink_mgate     h, m, f, g rows of IR_D: (1 - tanh f) h + tanh g m (the message gate's end)
//   ink_ogate     o, g rows of IR_D: o sigmoid(g) (the attention's output gate)
//   ink_conv      x (IR_D), the IR_T - 1 rows before (oldest first), the taps by lag (IR_T
//                 rows, lag 0 the token's, already over sqrt(T + 1) and with the residual's 1
//                 added to lag 0), and with IR_DYN the per-token taps (IR_G heads x IR_T, over
//                 sqrt(2 T + 1) here): y, then the next window
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/exp_f32.h"
#include "common/scalar_f32.h"

#ifndef IR_D
#define IR_D 2304
#endif

namespace {
constexpr int L = 16;
constexpr int D = IR_D;
using bf_t = aie::vector<bfloat16, L>;
using f_t = aie::vector<float, L>;
using acc_t = aie::accum<accfloat, L>;
static_assert(D % L == 0, "rows of whole vectors");

inline f_t load_f(const bfloat16 *p) { return acc_t(aie::load_v<L>(p)).to_vector<float>(); }
inline void store_b(bfloat16 *p, f_t v) { aie::store_v(p, acc_t(v).to_vector<bfloat16>()); }
inline f_t bcast(float v) { return aie::broadcast<float, L>(v); }

// sum of x^2 over a row of n (a multiple of 32)
inline float sumsq(const bfloat16 *x, int n) {
  aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
  for (int i = 0; i < n; i += 32) {
    aie::vector<bfloat16, 32> v = aie::load_v<32>(x + i);
    acc = aie::mac_square(acc, v);
  }
  return aie::reduce_add(acc.to_vector<float>());
}

inline float dot(const bfloat16 *a, const bfloat16 *b, int n) {
  aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
  for (int i = 0; i < n; i += 32)
    acc = aie::mac(acc, aie::load_v<32>(a + i), aie::load_v<32>(b + i));
  return aie::reduce_add(acc.to_vector<float>());
}

// exp(x) of 16 lanes
inline f_t expv(f_t x) { return exp_f32<L>(acc_t(x)).to_vector<float>(); }

// tanh x = 1 - 2 / (1 + e^(2x))
inline f_t tanhv(f_t x) {
  f_t e = expv(aie::mul(x, 2.0f).to_vector<float>());
  f_t r = aie::inv(aie::add(e, bcast(1.0f)));
  acc_t t(bcast(1.0f));
  return aie::msc(t, r, bcast(2.0f)).to_vector<float>();
}

// 1 / (1 + e^-x)
inline f_t sigmoidv(f_t x) {
  f_t e = expv(aie::mul(x, -1.0f).to_vector<float>());
  return aie::inv(aie::add(e, bcast(1.0f)));
}

inline void conv_even() { aie::set_rounding(aie::rounding_mode::conv_even); }
} // namespace

extern "C" {

#ifdef IR_K
// in: IR_K states, then IR_N queries (rows of D); out: IR_N rows.
void ink_attnres(const bfloat16 *restrict in, bfloat16 *restrict out) {
  conv_even();
  static_assert(IR_K <= L, "up to 16 states");
  const bfloat16 *S = in;
  const bfloat16 *Q = in + IR_K * D;
  alignas(64) float inv[L];
  alignas(64) float sc[L];
  for (int i = 0; i < IR_K; i++) {
    float ms = scalar_mul(sumsq(S + i * D, D), 1.0f / D);
    inv[i] = scalar_invsqrt(ms + 1e-6f);
  }
  const float rs = 1.0f / __builtin_sqrtf((float)D);
  for (int j = 0; j < IR_N; j++) {
    for (int i = 0; i < L; i++)
      sc[i] = -1e30f;
    for (int i = 0; i < IR_K; i++)
      sc[i] = scalar_mul(scalar_mul(dot(Q + j * D, S + i * D, D), inv[i]), rs);
    f_t s = aie::load_v<L>(sc);
    float mx = aie::reduce_max(s);
    f_t e = expv(aie::sub(s, bcast(mx)));
    float z = aie::reduce_add(e);
    f_t p = aie::mul(e, aie::inv(bcast(z))).to_vector<float>();
    aie::store_v(sc, p);
    for (int i = 0; i < IR_K; i++)
      sc[i] = scalar_mul(sc[i], inv[i]);
#ifdef IR_NORMW
    // the output RMS normed (eps IR_EPS) times the weight's row j (after the queries in in):
    // the sum of its squares first, then the output made again (no row buffer: the object holds
    // the core's memory)
    acc_t ss = aie::zeros<accfloat, L>();
    for (int c = 0; c < D; c += L) {
      acc_t acc = aie::zeros<accfloat, L>();
      for (int i = 0; i < IR_K; i++)
        acc = aie::mac(acc, load_f(S + i * D + c), bcast(sc[i]));
      f_t v = acc.to_vector<float>();
      ss = aie::mac(ss, v, v);
    }
    const float f = scalar_invsqrt(scalar_mul(aie::reduce_add(ss.to_vector<float>()), 1.0f / D) + IR_EPS);
    for (int i = 0; i < IR_K; i++)
      sc[i] = scalar_mul(sc[i], f);
    const bfloat16 *w = Q + IR_N * D + j * D;
    for (int c = 0; c < D; c += L) {
      acc_t acc = aie::zeros<accfloat, L>();
      for (int i = 0; i < IR_K; i++)
        acc = aie::mac(acc, load_f(S + i * D + c), bcast(sc[i]));
      store_b(out + j * D + c, aie::mul(acc.to_vector<float>(), load_f(w + c)).to_vector<float>());
    }
#else
    for (int c = 0; c < D; c += L) {
      acc_t acc = aie::zeros<accfloat, L>();
      for (int i = 0; i < IR_K; i++)
        acc = aie::mac(acc, load_f(S + i * D + c), bcast(sc[i]));
      aie::store_v(out + j * D + c, acc.to_vector<bfloat16>());
    }
#endif
  }
}
#endif

#ifdef IR_R
// in: IR_R rows of D (then the scale's IR_R rows with IR_SCALE); out: IR_R rows.
void ink_heads(const bfloat16 *restrict in, bfloat16 *restrict out) {
  conv_even();
  alignas(64) float row[D];
  for (int r = 0; r < IR_R; r++) {
    const bfloat16 *x = in + r * D;
    acc_t ss = aie::zeros<accfloat, L>();
    for (int c = 0; c < D; c += L) {
      f_t v = load_f(x + c);
#ifdef IR_SCALE
      v = aie::mul(v, load_f(in + IR_R * D + r * D + c)).to_vector<float>();
#endif
      aie::store_v(row + c, v);
      ss = aie::mac(ss, v, v);
    }
    float s = aie::reduce_add(ss.to_vector<float>());
#if IR_MODE == 0
    // x min(thr / (|x| + 1e-6), 1)
    float n = s > 0.0f ? scalar_mul(s, scalar_invsqrt(s)) : 0.0f;
    f_t f = aie::min(aie::mul(aie::inv(bcast(n + 1e-6f)), (float)IR_THR).to_vector<float>(), bcast(1.0f));
#else
    f_t f = bcast(scalar_invsqrt(scalar_mul(s, 1.0f / D) + IR_EPS));
#endif
    for (int c = 0; c < D; c += L)
      store_b(out + r * D + c, aie::mul(aie::load_v<L>(row + c), f).to_vector<float>());
  }
}
#endif

#ifdef IR_NORM2
// in: two rows of D; out: each over its RMS.
void ink_norm2(const bfloat16 *restrict in, bfloat16 *restrict out) {
  conv_even();
  for (int r = 0; r < 2; r++) {
    const bfloat16 *x = in + r * D;
    f_t f = bcast(scalar_invsqrt(scalar_mul(sumsq(x, D), 1.0f / D) + IR_EPS));
    for (int c = 0; c < D; c += L)
      store_b(out + r * D + c, aie::mul(load_f(x + c), f).to_vector<float>());
  }
}
#endif

#ifdef IR_MGATE
// in: h, m, f, g; out: (1 - tanh f) h + tanh g m.
void ink_mgate(const bfloat16 *restrict in, bfloat16 *restrict out) {
  conv_even();
  for (int c = 0; c < D; c += L) {
    f_t h = load_f(in + c), m = load_f(in + D + c);
    f_t tf = tanhv(load_f(in + 2 * D + c)), tg = tanhv(load_f(in + 3 * D + c));
    acc_t a(h);
    a = aie::msc(a, tf, h);
    a = aie::mac(a, tg, m);
    aie::store_v(out + c, a.to_vector<bfloat16>());
  }
}
#endif

#ifdef IR_OGATE
// in: o, g; out: o sigmoid(g).
void ink_ogate(const bfloat16 *restrict in, bfloat16 *restrict out) {
  conv_even();
  for (int c = 0; c < D; c += L)
    store_b(out + c, aie::mul(load_f(in + c), sigmoidv(load_f(in + D + c))).to_vector<float>());
}
#endif

#ifdef IR_T
// in: x, the window (T - 1 rows, oldest first), taps by lag (T rows), [dyn (G x T)];
// out: y, the next window.
void ink_conv(const bfloat16 *restrict in, bfloat16 *restrict out) {
  conv_even();
  constexpr int T = IR_T;
  const bfloat16 *x = in;
  const bfloat16 *win = in + D;
  const bfloat16 *taps = win + (T - 1) * D;
#ifdef IR_DYN
  constexpr int G = IR_G;
  constexpr int HD = D / G;
  static_assert(HD % L == 0, "a head's channels whole vectors");
  const bfloat16 *dyn = taps + T * D;
  const float ds = 1.0f / __builtin_sqrtf(2.0f * T + 1.0f);
#endif
  for (int c = 0; c < D; c += L) {
    // lag 0 is x, lag k the window's row T-1-k
    acc_t acc = aie::mul(load_f(x + c), load_f(taps + c));
    for (int k = 1; k < T; k++)
      acc = aie::mac(acc, load_f(win + (T - 1 - k) * D + c), load_f(taps + k * D + c));
#ifdef IR_DYN
    const int g = c / HD;
    acc = aie::mac(acc, load_f(x + c), bcast(scalar_mul((float)dyn[g * T], ds)));
    for (int k = 1; k < T; k++)
      acc = aie::mac(acc, load_f(win + (T - 1 - k) * D + c), bcast(scalar_mul((float)dyn[g * T + k], ds)));
#endif
    aie::store_v(out + c, acc.to_vector<bfloat16>());
    for (int r = 0; r < T - 2; r++)
      aie::store_v(out + D + r * D + c, aie::load_v<L>(win + (r + 1) * D + c));
    aie::store_v(out + D + (T - 2) * D + c, aie::load_v<L>(x + c));
  }
}
#endif

} // extern "C"

#ifdef IR_REL
// in: r (IR_REL rows of IR_DREL), proj (IR_DREL rows of D); out: IR_REL rows of D, r @ proj.
extern "C" void ink_rel(const bfloat16 *restrict in, bfloat16 *restrict out) {
  conv_even();
  const bfloat16 *proj = in + IR_REL * IR_DREL;
  for (int h = 0; h < IR_REL; h++) {
    for (int c = 0; c < D; c += L) {
      acc_t acc = aie::zeros<accfloat, L>();
      for (int i = 0; i < IR_DREL; i++)
        acc = aie::mac(acc, load_f(proj + i * D + c), bcast((float)in[h * IR_DREL + i]));
      aie::store_v(out + h * D + c, acc.to_vector<bfloat16>());
    }
  }
}
#endif

#ifdef IR_CONV2
// A short convolution of one token whose inputs are kept by position (iron_inkling2_ops's
// ConvStep). in: x (IR_D), the taps by lag (IR_T rows, as ink_conv's), with IR_DYN the per-token
// taps (IR_G x IR_T, padded to 16), then the IR_T - 1 rows read from the cache, the first at
// max(P - T + 1, 0); nprev = min(P, T - 1) of them are the positions before P, the last
// nprev rows read. out: y, then x again (written to the cache at row P).
extern "C" void ink_conv2(const bfloat16 *restrict in, bfloat16 *restrict out, int32_t nprev) {
  conv_even();
  constexpr int T = IR_T;
#ifdef IR_XR
  // x the sum of IR_XR rows (the experts' parts), rounded once to bf16 (the cache's row)
  alignas(64) static bfloat16 xs[D];
  for (int c = 0; c < D; c += L) {
    acc_t a = aie::zeros<accfloat, L>();
    for (int r = 0; r < IR_XR; r++)
      a = aie::add(a, load_f(in + r * D + c));
    aie::store_v(xs + c, a.to_vector<bfloat16>());
  }
  const bfloat16 *x = xs;
  const bfloat16 *taps = in + IR_XR * D;
#else
  const bfloat16 *x = in;
  const bfloat16 *taps = in + D;
#endif
#ifdef IR_DYN
  constexpr int G = IR_G;
  constexpr int HD = D / G;
  static_assert(HD % L == 0, "a head's channels whole vectors");
  const bfloat16 *dyn = taps + T * D;
  const bfloat16 *rows = dyn + 16;
  const float ds = 1.0f / __builtin_sqrtf(2.0f * T + 1.0f);
#else
  const bfloat16 *rows = taps + T * D;
#endif
  const int miss = (T - 1) - nprev; // window rows (oldest first) with no position before 0
#ifdef IR_RES
  const bfloat16 *res = rows + (T - 1) * D; // the residual added to y
#endif
  for (int c = 0; c < D; c += L) {
    acc_t acc = aie::mul(load_f(x + c), load_f(taps + c));
#ifdef IR_DYN
    const int g = c / HD;
    acc = aie::mac(acc, load_f(x + c), bcast(scalar_mul((float)dyn[g * T], ds)));
#endif
    for (int k = 1; k < T; k++) {
      const int j = T - 1 - k; // the window's row of lag k
      if (j < miss)
        continue;
      f_t r = load_f(rows + (j - miss) * D + c);
      acc = aie::mac(acc, r, load_f(taps + k * D + c));
#ifdef IR_DYN
      acc = aie::mac(acc, r, bcast(scalar_mul((float)dyn[g * T + k], ds)));
#endif
    }
#ifdef IR_RES
    acc = aie::add(acc, load_f(res + c));
#endif
    aie::store_v(out + c, acc.to_vector<bfloat16>());
    aie::store_v(out + D + c, aie::load_v<L>(x + c));
  }
}
#endif

#ifdef IR_PREP
// A key-value group's attention inputs of one token (iron_inkling2_ops's PrepStep). in: its
// IR_PR query heads (rows of IR_D) and their scales, its relative states (rows of IR_DR) and
// their scales, its key and its value (IR_D each, after the convolution); out: the queries L2
// clipped to IR_QT after their scales, the relative states clipped to IR_RT, then the key clipped
// to IR_QT and the value RMS normed (eps IR_EPS) side by side (the cache's row of the group).
namespace {
inline void clip_rows(const bfloat16 *x, const bfloat16 *sc, bfloat16 *out, int rows, int n, float thr) {
  for (int r = 0; r < rows; r++) {
    acc_t ss = aie::zeros<accfloat, L>();
    alignas(64) float row[IR_D];
    for (int c = 0; c < n; c += L) {
      f_t v = load_f(x + r * n + c);
      if (sc)
        v = aie::mul(v, load_f(sc + r * n + c)).to_vector<float>();
      aie::store_v(row + c, v);
      ss = aie::mac(ss, v, v);
    }
    float s = aie::reduce_add(ss.to_vector<float>());
    float nr = s > 0.0f ? scalar_mul(s, scalar_invsqrt(s)) : 0.0f;
    f_t f = aie::min(aie::mul(aie::inv(bcast(nr + 1e-6f)), thr).to_vector<float>(), bcast(1.0f));
    for (int c = 0; c < n; c += L)
      store_b(out + r * n + c, aie::mul(aie::load_v<L>(row + c), f).to_vector<float>());
  }
}
} // namespace

extern "C" void ink_prep(const bfloat16 *restrict in, bfloat16 *restrict out) {
  conv_even();
  constexpr int R = IR_PR, DD = IR_D, DR = IR_DR;
  const bfloat16 *q = in, *qs = q + R * DD, *r = qs + R * DD, *rs = r + R * DR, *k = rs + R * DR, *v = k + DD;
  bfloat16 *oq = out, *orr = oq + R * DD, *ok = orr + R * DR, *ov = ok + DD;
  clip_rows(q, qs, oq, R, DD, IR_QT);
  clip_rows(r, rs, orr, R, DR, IR_RT);
  clip_rows(k, nullptr, ok, 1, DD, IR_QT);
  f_t f = bcast(scalar_invsqrt(scalar_mul(sumsq(v, DD), 1.0f / DD) + IR_EPS));
  for (int c = 0; c < DD; c += L)
    store_b(ov + c, aie::mul(load_f(v + c), f).to_vector<float>());
}
#endif
