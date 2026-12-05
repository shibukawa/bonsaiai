//===- inkling2_step.cc - Inkling 2's decode step on one array -*- C++ -*-===//
//
// The kernels of tools/amd/iron_inkling2_step.py's InkStep: Inkling 2's operators as phases of
// one core program, so that the array is configured once (an operator of its own is configured
// again each time it follows another: about 0.5 ms for a 32-core GEMV, iron_inkling2_ops's
// measurement). The core's loop is one frame for every phase, as iron_gptoss_layer.py's:
//
//   plan    the phase's counts into cnt: [0] kind, [1] out-groups, [2] weight blocks an out-group,
//           [3] objects out an out-group, [4] objects of x after the first, [5] objects out at the
//           end, [8] whether the core takes part, [9] the phase's flags; [6] the core's column and
//           [7] its place in it are the build's
//   begin   on x's first object (ST_XO bf16)
//   block   on each weight block (ST_B bytes, every form's padded to it)
//   emit    an object out (32 bf16) after an out-group's blocks
//   xblock  on each further object of x
//   tail    an object out at the phase's end
//
// A phase's word (iron_inkling2_step.py's desc): kind (4 bits), flags (4), out-groups a core
// (12), k-blocks (8). The kinds:
//
//   G   a projection: I4 blocks (kernels/inkling2_i4.cc's) of ST_KT in-features on x quantized
//       here to int8 by 16; flag GATED: x = o sigmoid(g), o and g side by side in x's object
//   E1  the experts' gate and up (kernels/inkling2_moe.cc's NV, or Q8 with flag Q8 in blocks of
//       ST_KT / 2), an expert a column: by out-group, the gate's k-blocks then the up's; out
//       Inkling2LoopSoftcappedSwiGLU times the expert's routing weight (x: x, then the weights)
//   E2  their down, an expert a column (x: its activations), out its part of the output
//   R   the router's partial sums: a column the in-features ST_RK c .., a core 32 of the 128
//       experts, bf16 blocks of 96 in-features; out 32 float32 (two objects)
//   T   the routing (column 0's last core): the partial sums added, sigmoid, the top ST_TOP of
//       sigmoid + bias, their weights over their sum times ST_SCALE; out the next command's
//       scratchpad words (two objects) and the weights (moe_route_sigmoid.cc's)
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/exp_f32.h"
#include "common/scalar_f32.h"

#ifndef ST_KT
#define ST_KT 384
#endif
#ifndef ST_GCAP
#define ST_GCAP 4.0f
#endif
#ifndef ST_UCAP
#define ST_UCAP 25.0f
#endif
#ifndef ST_EXPERTS
#define ST_EXPERTS 128
#endif
#ifndef ST_TOP
#define ST_TOP 8
#endif
#ifndef ST_SCALE
#define ST_SCALE 8.0f
#endif
#ifndef ST_SLOTS
#define ST_SLOTS 32
#endif

#define ST_COLD __attribute__((minsize))
#ifndef ST_TAG
#define ST_TAG base
#endif
#define ST_CAT2(a, b) a##_##b
#define ST_CAT(a, b) ST_CAT2(a, b)
#define ST_FN(n) ST_CAT(ST_TAG, n)

namespace {
using bf = bfloat16;
constexpr int MT = 32, PR = 16, KT = ST_KT, G16 = 16;
constexpr int ST_XO = 8192;    // x's object (bf16)
constexpr int ST_B = 7680;     // a weight block's bytes
constexpr int ST_KMAX = 3072;  // the in-features a projection takes at most
constexpr int ST_RK = 288;     // R: a column's in-features (2304 / 8)
constexpr int ST_RKT = 96;     // R: a block's
constexpr int ST_COLS = 8;
constexpr int ST_PROG = 2048;  // T: the program's place in x's object (after the partial sums, bf16)
enum { K_G = 1, K_E1 = 2, K_E2 = 3, K_R = 4, K_T = 5 };
enum { F_GATED = 1, F_Q8 = 2 };
using acc_t = aie::accum<accfloat, PR>;
using f_t = aie::vector<float, PR>;

struct state_t {
  alignas(64) float acc[MT];
  alignas(64) float g[MT];
  alignas(64) float u[MT];
  alignas(64) int8_t xq[ST_KMAX];
  alignas(64) float xs[ST_KMAX / G16];
  alignas(64) int32_t words[ST_SLOTS];
  alignas(64) bf wout[32];
};

inline f_t bcast(float v) { return aie::broadcast<float, PR>(v); }
inline f_t expv(f_t x) { return exp_f32<PR>(acc_t(x)).to_vector<float>(); }
inline f_t load_f(const bf *p) { return acc_t(aie::load_v<PR>(p)).to_vector<float>(); }

// --- I4 (kernels/inkling2_i4.cc's block) ---
struct i4_blk_t {
  uint8_t codes[KT / G16][2][G16 * 16 / 2];
  bf scales[KT / G16][MT];
};

ST_COLD void quant_x(const bf *x, state_t *st, int k) {
  for (int g = 0; g < k / G16; g++) {
    f_t v = load_f(x + g * G16);
    float m = aie::reduce_max(aie::abs(v));
    float s = m > 0.0f ? scalar_mul(m, 1.0f / 127.0f) : 1.0f;
    st->xs[g] = s;
    f_t r = aie::mul(v, aie::inv(bcast(s))).to_vector<float>();
    aie::vector<int16_t, 16> qi = aie::to_fixed<int16_t>(r, 0);
    aie::store_v(st->xq + g * G16, qi.pack<int8_t>());
  }
}

void i4_block(const uint8_t *block, state_t *st, int kb) {
  const i4_blk_t *A = reinterpret_cast<const i4_blk_t *>(block);
  acc_t c0(aie::load_v<16>(st->acc)), c1(aie::load_v<16>(st->acc + 16));
  const int g0 = kb * (KT / G16);
  for (int g = 0; g < KT / G16; g++) {
    aie::vector<int8_t, 64> a = aie::zeros<int8_t, 64>();
    a.insert(0, aie::load_v<16>(st->xq + (g0 + g) * G16));
    const float sx = st->xs[g0 + g];
#pragma clang loop unroll(full)
    for (int strip = 0; strip < 2; strip++) {
      aie::mmul<4, 16, 16, int8, int4> m;
      m.mul(a, aie::load_v<256>(reinterpret_cast<const int4 *>(A->codes[g][strip])));
      f_t f = aie::to_float(m.to_vector<int32_t>().extract<16>(0), 0);
      f_t sc = aie::mul(load_f(A->scales[g] + 16 * strip), sx).to_vector<float>();
      if (strip == 0)
        c0 = aie::mac(c0, f, sc);
      else
        c1 = aie::mac(c1, f, sc);
    }
  }
  aie::store_v(st->acc, c0.to_vector<float>());
  aie::store_v(st->acc + 16, c1.to_vector<float>());
}

// --- NV and Q8 (kernels/inkling2_moe.cc's blocks): NV KT in-features, Q8 KT / 2 ---
constexpr int KQ = KT / 2;
inline aie::vector<int8_t, 8 * PR> nv_codes(const uint8_t *codes, int u) {
  aie::vector<uint4, 8 * PR> c4 = aie::load_v<8 * PR>(reinterpret_cast<const uint4 *>(codes + u * 4 * PR));
  aie::vector<uint8_t, 8 * PR> c = aie::unpack(c4);
  aie::vector<int8_t, 8 * PR> m = aie::vector_cast<int8_t>(aie::bit_and(uint8_t(7), c));
  aie::vector<int8_t, 8 * PR> m2 = aie::sub(aie::upshift(m, 1), int8_t(4));
  aie::vector<int8_t, 8 * PR> m4 = aie::sub(aie::upshift(m, 2), int8_t(16));
  aie::vector<int8_t, 8 * PR> v = aie::max(m, aie::max(m2, m4));
  return aie::select(v, aie::neg(v), aie::ge(c, uint8_t(8)));
}

// c[0:32] += W x (x KT or KQ in-features), the codes then the scales a group (16 or 32) of them
template <bool Q8>
void ex_block(const uint8_t *block, const bf *x, float *c) {
  constexpr int K = Q8 ? KQ : KT;
  constexpr int G = Q8 ? 32 : 16;
  const uint8_t *codes = block;
  const bf *scales = reinterpret_cast<const bf *>(block + (Q8 ? MT * K : MT * K / 2));
  int u = 0;
  for (int row = 0; row < MT; row += PR) {
    acc_t ca(aie::load_v<PR>(c + row));
    const bf *xb = x;
    for (int g = 0; g < K / G; g++) {
      aie::vector<bf, PR> sc = aie::load_v<PR>(scales + g * MT + row);
      aie::vector<bf, 8 * PR> ab[G / 8];
#pragma clang loop unroll(full)
      for (int s = 0; s < G / 8; s++) {
        aie::vector<int8_t, 8 * PR> a = Q8 ? aie::load_v<8 * PR>(reinterpret_cast<const int8_t *>(codes + (u + s) * 8 * PR))
                                           : nv_codes(codes, u + s);
        aie::accum<accfloat, 8 * PR> af;
        af.from_vector(aie::to_float(a, 0));
        ab[s] = af.template to_vector<bf>();
      }
      aie::vector<bf, G> xv = aie::load_v<G>(xb);
      acc_t t = aie::mul(ab[0].template extract<PR>(0), xv.get(0));
#pragma clang loop unroll(full)
      for (int s = 0; s < G / 8; s++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) {
          if (s == 0 && k == 0)
            continue;
          t = aie::mac(t, ab[s].template extract<PR>(k), xv.get(s * 8 + k));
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

ST_COLD void zero32(float *a) {
  for (int i = 0; i < MT; i += PR)
    aie::store_v(a + i, aie::zeros<float, PR>());
}

ST_COLD void out32(const float *a, bf *y) {
  for (int i = 0; i < MT; i += PR)
    aie::store_v(y + i, acc_t(aie::load_v<PR>(a + i)).to_vector<bf>());
}

// cap tanh(x / cap) = cap - 2 cap / (1 + e^(2 x / cap))
inline f_t softcap(f_t x, float cap) {
  f_t e = expv(aie::mul(x, 2.0f / cap).to_vector<float>());
  f_t r = aie::inv(aie::add(e, bcast(1.0f)));
  acc_t t(bcast(cap));
  return aie::msc(t, r, bcast(2.0f * cap)).to_vector<float>();
}

ST_COLD void glu(const state_t *st, float w, bf *y) {
  for (int i = 0; i < MT; i += PR) {
    f_t gv = aie::load_v<PR>(st->g + i), uv = aie::load_v<PR>(st->u + i);
    f_t sg = aie::inv(aie::add(expv(aie::mul(gv, -1.0f).to_vector<float>()), bcast(1.0f)));
    f_t a = aie::mul(softcap(gv, ST_GCAP), sg).to_vector<float>();
    f_t b = aie::mul(softcap(uv, ST_UCAP), w).to_vector<float>();
    aie::store_v(y + i, aie::mul(a, b).to_vector<bf>());
  }
}

#ifdef ST_ROUTE
// moe_route_sigmoid.cc's routing on the logits: the chosen's weights into st->wout, the words
// into st->words. Kept off the stack (a core's is 1 KiB).
alignas(64) static float sv[ST_EXPERTS], pick[ST_EXPERTS], lane[16];
ST_COLD void route(const float *logits, const int32_t *program, state_t *st) {
  const bf *bias = reinterpret_cast<const bf *>(program + 4 * ST_SLOTS);
  for (int i = 0; i < ST_EXPERTS; i += 16) {
    for (int j = 0; j < 16; j++)
      lane[j] = -logits[i + j];
    aie::store_v(sv + i, exp_f32<16>(acc_t(aie::load_v<16>(lane))).to_vector<float>());
    for (int j = 0; j < 16; j++) {
      sv[i + j] = 1.0f / (1.0f + sv[i + j]);
      pick[i + j] = sv[i + j] + (float)bias[i + j];
    }
  }
  int32_t id[ST_TOP];
  float sum = 0;
  for (int k = 0; k < ST_TOP; k++) {
    int at = 0;
    for (int i = 1; i < ST_EXPERTS; i++)
      if (pick[i] > pick[at])
        at = i;
    id[k] = at;
    sum += sv[at];
    pick[at] = -__builtin_inff();
  }
  for (int i = 0; i < 32; i++)
    st->wout[i] = (bf)0.0f;
  const float norm = ST_SCALE / (sum + 1e-20f);
  for (int k = 0; k < ST_TOP; k++)
    st->wout[k] = (bf)(sv[id[k]] * norm);
  for (int s = 0; s < ST_SLOTS; s++) {
    const int32_t *p = program + 4 * s;
    const int32_t x = p[0] < 0 ? p[2] : id[p[0]] * p[1] + p[2];
    st->words[s] = x << p[3];
  }
}
#endif
} // namespace

extern "C" {

// The counts of phase ph, its word the ph-th of the step's six.
ST_COLD void ST_FN(st_plan)(int32_t *cnt, int32_t ph, int32_t k0, int32_t k1, int32_t k2, int32_t k3, int32_t k4,
                            int32_t k5) {
  const int32_t ks[6] = {k0, k1, k2, k3, k4, k5};
  const int32_t desc = ks[ph];
  const int kind = desc & 15, flags = (desc >> 4) & 15, groups = (desc >> 8) & 4095, kbs = (desc >> 20) & 255;
  cnt[0] = kind;
  cnt[9] = flags;
  cnt[1] = groups;
  cnt[2] = kind == K_E1 ? 2 * kbs : kbs;
  cnt[3] = kind == K_R ? 2 : (kind == K_T ? 0 : 1);
  cnt[4] = 0;
  cnt[5] = kind == K_T ? 3 : 0;
  cnt[8] = kind == K_T ? cnt[6] == 0 : 1;
  cnt[10] = kbs;
}

ST_COLD void ST_FN(st_begin)(bf *x, float *state, const int32_t *cnt) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  state_t *st = reinterpret_cast<state_t *>(state);
  const int kind = cnt[0];
  if (kind == K_G) {
    const int k = cnt[10] * KT;
    if (cnt[9] & F_GATED) // x = o sigmoid(g)
      for (int i = 0; i < k; i += PR) {
        f_t s = aie::inv(aie::add(expv(aie::mul(load_f(x + k + i), -1.0f).to_vector<float>()), bcast(1.0f)));
        aie::store_v(x + i, aie::mul(load_f(x + i), s).to_vector<bf>());
      }
    quant_x(x, st, k);
  }
#ifdef ST_ROUTE
  else if (kind == K_T) { // the 8 columns' partial sums ([column][core][32 float32]) added, routed
    alignas(64) static float logit[ST_EXPERTS];
    const float *part = reinterpret_cast<const float *>(x);
    for (int r = 0; r < ST_EXPERTS; r += 16) {
      f_t v = aie::zeros<float, 16>();
      for (int l = 0; l < ST_COLS; l++)
        v = aie::add(v, aie::load_v<16>(part + l * ST_EXPERTS + r));
      aie::store_v(logit + r, v);
    }
    route(logit, reinterpret_cast<const int32_t *>(x + ST_PROG), st);
  }
#endif
}

void ST_FN(st_block)(const uint8_t *block, const bf *x, float *state, const int32_t *cnt, int32_t o, int32_t b) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  state_t *st = reinterpret_cast<state_t *>(state);
  const int kind = cnt[0];
  const int kbs = cnt[10];
  if (kind == K_G) {
    if (b == 0)
      zero32(st->acc);
    i4_block(block, st, b);
  } else if (kind == K_E1) {
    const bool up = b >= kbs;
    const int kb = up ? b - kbs : b;
    float *acc = up ? st->u : st->g;
    if (kb == 0)
      zero32(acc);
    if (cnt[9] & F_Q8)
      ex_block<true>(block, x + KQ * kb, acc);
    else
      ex_block<false>(block, x + KT * kb, acc);
  } else if (kind == K_E2) {
    if (b == 0)
      zero32(st->acc);
    if (cnt[9] & F_Q8)
      ex_block<true>(block, x + KQ * b, st->acc);
    else
      ex_block<false>(block, x + KT * b, st->acc);
  } else if (kind == K_R) { // 32 experts by 96 in-features (bf16, [in-feature][expert]) of the column's
    if (b == 0)
      zero32(st->acc);
    const bf *w = reinterpret_cast<const bf *>(block);
    const bf *xk = x + ST_RK * cnt[6] + ST_RKT * b;
    acc_t a0(aie::load_v<16>(st->acc)), a1(aie::load_v<16>(st->acc + 16));
    for (int k = 0; k < ST_RKT; k++) {
      a0 = aie::mac(a0, aie::load_v<16>(w + k * MT), xk[k]);
      a1 = aie::mac(a1, aie::load_v<16>(w + k * MT + 16), xk[k]);
    }
    aie::store_v(st->acc, a0.to_vector<float>());
    aie::store_v(st->acc + 16, a1.to_vector<float>());
  }
}

ST_COLD void ST_FN(st_emit)(float *state, const bf *x, const int32_t *cnt, int32_t o, int32_t q, bf *y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  state_t *st = reinterpret_cast<state_t *>(state);
  const int kind = cnt[0];
  if (kind == K_E1) {
    glu(st, (float)x[cnt[10] * (cnt[9] & F_Q8 ? KQ : KT) + cnt[6]], y);
  } else if (kind == K_R) { // 16 of the partial sums as float32 (32 bf16 places)
    aie::store_v(reinterpret_cast<float *>(y), aie::load_v<16>(st->acc + 16 * q));
  } else {
    out32(st->acc, y);
  }
}

void ST_FN(st_xblock)(const bf *xb, float *state, const int32_t *cnt, int32_t b) {}

ST_COLD void ST_FN(st_tail)(float *state, const int32_t *cnt, int32_t q, bf *y) {
  state_t *st = reinterpret_cast<state_t *>(state);
#ifdef ST_ROUTE
  if (cnt[0] == K_T) { // the words (two objects of 16), then the weights
    if (q < 2)
      aie::store_v(reinterpret_cast<int32_t *>(y), aie::load_v<16>(st->words + 16 * q));
    else
      aie::store_v(y, aie::load_v<32>(st->wout));
    return;
  }
#endif
  aie::store_v(y, aie::zeros<bf, 32>());
}

} // extern "C"
