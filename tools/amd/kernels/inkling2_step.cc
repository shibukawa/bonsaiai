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
//       scratchpad words and the weights (moe_route_sigmoid.cc's)
//
// A core's object out is ST_YO (8) bf16: a GEMV's out-group 4 of them. The row phases take a
// core 72 of a row's 2304 channels (the column's 288, the core's at 72 j), every core of 32:
//
//   CV  a short convolution of the token (iron_inkling2_ops's ConvStep): x the sum of its rows
//       (kbs of them), the taps by lag, the T - 1 rows before (nprev of them the positions
//       before 0 < P), flag RES a residual added; out y, then x (the cache's row P)
//   AR1 an attention residual's partial sums over the core's channels: each state's squares,
//       each query's dot with each state (states: kbs block states and x; groups queries)
//   AR2 the partial sums added: the states' RMS, the softmax of the queries' scaled dots, the
//       outputs' channels (out n x 9 objects); flag NORM: then each output's partial squares
//   AR3 RMSNorm of AR2's outputs times the weights' rows (flag NORM's)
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

#define ST_COLD __attribute__((minsize, noinline))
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
constexpr int ST_YO = 8;       // a core's object out (bf16)
constexpr int ST_D = 2304;     // a row's channels
constexpr int ST_CW = 288;     // a column's
constexpr int ST_CS = 72;      // a core's
constexpr int ST_PART = 64;    // AR: a core's partial sums (bf16 places: 32 float32)
constexpr int ST_CORES = 4;
#ifndef ST_TAPS
#define ST_TAPS 4
#endif
#ifndef ST_EPS
#define ST_EPS 1e-6f
#endif
enum { K_G = 1, K_E1 = 2, K_E2 = 3, K_R = 4, K_T = 5, K_CV = 6, K_AR1 = 7, K_AR2 = 8, K_AR3 = 9 };
enum { F_GATED = 1, F_Q8 = 2, F_RES = 4, F_NORM = 8 };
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
  alignas(64) bf yb[MT];              // an out-group's 32 out (its 4 objects)
  alignas(64) bf row[4 * ST_CS];      // a row phase's out (up to 4 rows of the core's 72)
  alignas(64) bf row2[ST_CS];         // CV: x (the cache's row)
  alignas(64) float part[32];         // AR: partial sums
};

inline f_t bcast(float v) { return aie::broadcast<float, PR>(v); }
// one copy of exp_f32 (always inlined, long) for every caller: a core's program is 16 KB
__attribute__((noinline)) f_t expv(f_t x) { return exp_f32<PR>(acc_t(x)).to_vector<float>(); }
inline f_t load_f(const bf *p) { return acc_t(aie::load_v<PR>(p)).to_vector<float>(); }

// --- I4 (kernels/inkling2_i4.cc's block) ---
struct i4_blk_t {
  uint8_t codes[KT / G16][2][G16 * 16 / 2];
  bf scales[KT / G16][MT];
};

ST_COLD void quant_x(const bf *x, state_t *st, int k) {
  for (int g = 0; g < k / G16; g++) {
    f_t v = load_f(x + g * G16);
    // the scale amax / 127, at least the smallest normal (a group of zeros quantizes to zeros)
    f_t m = aie::max(bcast(aie::reduce_max(aie::abs(v))), bcast(1.17549435e-38f));
    f_t sv = aie::mul(m, 1.0f / 127.0f).to_vector<float>();
    st->xs[g] = sv[0];
    f_t r = aie::mul(v, aie::inv(sv)).to_vector<float>();
    aie::vector<int16_t, 16> qi = aie::to_fixed<int16_t>(r, 0);
    aie::store_v(st->xq + g * G16, qi.pack<int8_t>());
  }
}

__attribute__((noinline)) void i4_block(const uint8_t *block, state_t *st, int kb) {
  const i4_blk_t *A = reinterpret_cast<const i4_blk_t *>(block);
  acc_t c0(aie::load_v<16>(st->acc)), c1(aie::load_v<16>(st->acc + 16));
  const int g0 = kb * (KT / G16);
  for (int g = 0; g < KT / G16; g++) {
    aie::vector<int8_t, 64> a = aie::zeros<int8_t, 64>();
    a.insert(0, aie::load_v<16>(st->xq + (g0 + g) * G16));
    const float sx = st->xs[g0 + g];
#pragma clang loop unroll(disable)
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
__attribute__((noinline)) aie::vector<int8_t, 8 * PR> nv_codes(const uint8_t *codes, int u) {
  aie::vector<uint4, 8 * PR> c4 = aie::load_v<8 * PR>(reinterpret_cast<const uint4 *>(codes + u * 4 * PR));
  aie::vector<uint8_t, 8 * PR> c = aie::unpack(c4);
  aie::vector<int8_t, 8 * PR> m = aie::vector_cast<int8_t>(aie::bit_and(uint8_t(7), c));
  aie::vector<int8_t, 8 * PR> m2 = aie::sub(aie::upshift(m, 1), int8_t(4));
  aie::vector<int8_t, 8 * PR> m4 = aie::sub(aie::upshift(m, 2), int8_t(16));
  aie::vector<int8_t, 8 * PR> v = aie::max(m, aie::max(m2, m4));
  return aie::select(v, aie::neg(v), aie::ge(c, uint8_t(8)));
}

// c[0:32] += W x (x KT in-features of NV, KQ of Q8), the codes then the scales: a group (16
// in-features, NV's scale; Q8's 32 share one) a step, one copy of the loop for both forms
__attribute__((noinline)) void ex_block(const uint8_t *block, const bf *x, float *c, bool q8) {
  const int K = q8 ? KQ : KT;
  const uint8_t *codes = block;
  const bf *scales = reinterpret_cast<const bf *>(block + (q8 ? MT * KQ : MT * KT / 2));
  int u = 0;
  for (int row = 0; row < MT; row += PR) {
    acc_t ca(aie::load_v<PR>(c + row));
    const bf *xb = x;
#pragma clang loop unroll(disable)
    for (int g = 0; g < K / G16; g++) {
      aie::vector<bf, PR> sc = aie::load_v<PR>(scales + (q8 ? g / 2 : g) * MT + row);
      aie::vector<bf, 8 * PR> ab[2];
#pragma clang loop unroll(full)
      for (int s = 0; s < 2; s++) {
        aie::vector<int8_t, 8 * PR> a = q8 ? aie::load_v<8 * PR>(reinterpret_cast<const int8_t *>(codes + (u + s) * 8 * PR))
                                           : nv_codes(codes, u + s);
        aie::accum<accfloat, 8 * PR> af;
        af.from_vector(aie::to_float(a, 0));
        ab[s] = af.template to_vector<bf>();
      }
      aie::vector<bf, G16> xv = aie::load_v<G16>(xb);
      acc_t t = aie::mul(ab[0].template extract<PR>(0), xv.get(0));
#pragma clang loop unroll(full)
      for (int s = 0; s < 2; s++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) {
          if (s == 0 && k == 0)
            continue;
          t = aie::mac(t, ab[s].template extract<PR>(k), xv.get(s * 8 + k));
        }
      }
      u += 2;
      xb += G16;
      aie::vector<bf, PR> hi = t.to_vector<bf>();
      aie::vector<bf, PR> lo = aie::mac(t, hi, bf(-1.0f)).to_vector<bf>();
      ca = aie::mac(ca, hi, sc);
      ca = aie::mac(ca, lo, sc);
    }
    aie::store_v(c + row, ca.to_vector<float>());
  }
}

// R: 32 experts by 96 in-features (bf16, [in-feature][expert]) of the column's
ST_COLD void r_block(const bf *w, const bf *xk, float *acc) {
  acc_t a0(aie::load_v<16>(acc)), a1(aie::load_v<16>(acc + 16));
  for (int k = 0; k < ST_RKT; k++) {
    a0 = aie::mac(a0, aie::load_v<16>(w + k * MT), xk[k]);
    a1 = aie::mac(a1, aie::load_v<16>(w + k * MT + 16), xk[k]);
  }
  aie::store_v(acc, a0.to_vector<float>());
  aie::store_v(acc + 16, a1.to_vector<float>());
}

ST_COLD void zero32(float *a) {
  for (int i = 0; i < MT; i += PR)
    aie::store_v(a + i, aie::zeros<float, PR>());
}

ST_COLD void out32(const float *a, bf *y) {
  for (int i = 0; i < MT; i += PR)
    aie::store_v(y + i, acc_t(aie::load_v<PR>(a + i)).to_vector<bf>());
}

// cap tanh(x / cap) = cap - 2 cap / (1 + e^(2 x / cap)), cap a constant (no float division in
// a core's code: soft float, long)
template <int CAPX1000>
inline f_t softcap(f_t x) {
  constexpr float cap = CAPX1000 / 1000.0f;
  f_t e = expv(aie::mul(x, 2.0f / cap).to_vector<float>());
  f_t r = aie::inv(aie::add(e, bcast(1.0f)));
  acc_t t(bcast(cap));
  return aie::msc(t, r, bcast(2.0f * cap)).to_vector<float>();
}

ST_COLD void glu(const state_t *st, float w, bf *y) {
  for (int i = 0; i < MT; i += PR) {
    f_t gv = aie::load_v<PR>(st->g + i), uv = aie::load_v<PR>(st->u + i);
    f_t sg = aie::inv(aie::add(expv(aie::mul(gv, -1.0f).to_vector<float>()), bcast(1.0f)));
    f_t a = aie::mul(softcap<int(ST_GCAP * 1000)>(gv), sg).to_vector<float>();
    f_t b = aie::mul(softcap<int(ST_UCAP * 1000)>(uv), w).to_vector<float>();
    aie::store_v(y + i, aie::mul(a, b).to_vector<bf>());
  }
}

#ifdef ST_ROUTE
// moe_route_sigmoid.cc's routing on the logits, vector work alone (scalar float is soft float,
// long code): s = sigmoid(logit) 16 at a time, the top ST_TOP of s + bias by repeated maxima (ties
// to the lower index), their weights s over their sum times ST_SCALE into st->wout, the words
// into st->words.
alignas(64) static float sv[ST_EXPERTS], pick[ST_EXPERTS];
ST_COLD void route(const float *logits, const int32_t *program, state_t *st) {
  const bf *bias = reinterpret_cast<const bf *>(program + 4 * ST_SLOTS);
  for (int i = 0; i < ST_EXPERTS; i += 16) {
    f_t s = aie::inv(aie::add(expv(aie::mul(aie::load_v<16>(logits + i), -1.0f).to_vector<float>()), bcast(1.0f)));
    aie::store_v(sv + i, s);
    aie::store_v(pick + i, aie::add(s, load_f(bias + i)));
  }
  int32_t id[ST_TOP];
  f_t chosen = aie::zeros<float, 16>();
  for (int t = 0; t < ST_TOP; t++) {
    f_t m = bcast(-1e30f);
    for (int i = 0; i < ST_EXPERTS; i += 16)
      m = aie::max(m, aie::load_v<16>(pick + i));
    const float top = aie::reduce_max(m);
    int at = 0;
    for (int i = ST_EXPERTS - 1; i >= 0; i--) // the lowest index of the maximum
      if (pick[i] == top)
        at = i;
    id[t] = at;
    chosen[t] = sv[at];
    pick[at] = -1e30f;
  }
  const f_t w = aie::mul(aie::mul(chosen, aie::inv(bcast(aie::reduce_add(chosen) + 1e-20f))).to_vector<float>(),
                         ST_SCALE).to_vector<float>();
  aie::store_v(st->wout, aie::accum<accfloat, 16>(w).to_vector<bf>());
  aie::store_v(st->wout + 16, aie::zeros<bf, 16>());
  for (int s = 0; s < ST_SLOTS; s++) {
    const int32_t *p = program + 4 * s;
    const int32_t x = p[0] < 0 ? p[2] : id[p[0]] * p[1] + p[2];
    st->words[s] = x << p[3];
  }
}
#endif

// --- the row phases: a core's 72 channels (at 72 j of the column's 288 in x's object's rows) ---

inline const bf *mine(const bf *rows, int r, const int32_t *cnt) { return rows + r * ST_CW + ST_CS * cnt[7]; }

// CV: x's object [x rows (kbs) | taps (ST_TAPS) | the rows before (ST_TAPS - 1) | residual]
ST_COLD void row_cv(const bf *x, state_t *st, const int32_t *cnt) {
  const int xr = cnt[10], nprev = cnt[11];
  const bf *taps = x + xr * ST_CW;
  const bf *before = taps + ST_TAPS * ST_CW;
  const bf *res = before + (ST_TAPS - 1) * ST_CW;
  const int miss = (ST_TAPS - 1) - nprev;
  for (int c = 0; c < ST_CS; c += 8) {
    aie::accum<accfloat, 8> xs = aie::zeros<accfloat, 8>();
    for (int r = 0; r < xr; r++)
      xs = aie::add(xs, aie::load_v<8>(mine(x, r, cnt) + c));
    aie::vector<bf, 8> xv = xs.to_vector<bf>(); // the sum rounded once (the cache's row)
    aie::store_v(st->row2 + c, xv);
    aie::accum<accfloat, 8> acc = aie::mul(xv, aie::load_v<8>(mine(taps, 0, cnt) + c));
    for (int k = 1; k < ST_TAPS; k++) {
      const int j = ST_TAPS - 1 - k;
      if (j < miss)
        continue;
      acc = aie::mac(acc, aie::load_v<8>(mine(before, j - miss, cnt) + c), aie::load_v<8>(mine(taps, k, cnt) + c));
    }
    if (cnt[9] & F_RES)
      acc = aie::add(acc, aie::load_v<8>(mine(res, 0, cnt) + c));
    aie::store_v(st->row + c, acc.to_vector<bf>());
  }
}

inline float dot72(const bf *a, const bf *b) {
  aie::accum<accfloat, 8> acc = aie::zeros<accfloat, 8>();
  for (int c = 0; c < ST_CS; c += 8)
    acc = aie::mac(acc, aie::load_v<8>(a + c), aie::load_v<8>(b + c));
  return aie::reduce_add(acc.to_vector<float>());
}

// AR1: x's object [states (kbs block states, then x) | queries (groups)]: part = each state's
// squares, then each query's dots with the states
ST_COLD void row_ar1(const bf *x, state_t *st, const int32_t *cnt) {
  const int k = cnt[10] + 1, n = cnt[12];
  for (int i = 0; i < 32; i++)
    st->part[i] = 0.0f;
  for (int i = 0; i < k; i++)
    st->part[i] = dot72(mine(x, i, cnt), mine(x, i, cnt));
  for (int j = 0; j < n; j++)
    for (int i = 0; i < k; i++)
      st->part[k + j * k + i] = dot72(mine(x, k + j, cnt), mine(x, i, cnt));
}

// AR2: x's object [every core's partial sums (32 x ST_PART) | states]: the outputs' channels.
// Vector work alone (no scalar float: soft float, long code): the states in lanes
ST_COLD void row_ar2(const bf *x, state_t *st, const int32_t *cnt) {
  const int k = cnt[10] + 1, n = cnt[12];
  const float *part = reinterpret_cast<const float *>(x);
  alignas(64) float tot[32];
  for (int i = 0; i < 32; i += 16) {
    f_t v = aie::zeros<float, 16>();
    for (int r = 0; r < ST_COLS * ST_CORES; r++)
      v = aie::add(v, aie::load_v<16>(part + r * (ST_PART / 2) + i));
    aie::store_v(tot + i, v);
  }
  // inv: each state's 1 / RMS (lanes past k unused)
  const f_t inv = aie::invsqrt(aie::add(aie::mul(aie::load_v<16>(tot), 1.0f / ST_D).to_vector<float>(), bcast(1e-6f)));
  const bf *S = x + ST_COLS * ST_CORES * ST_PART;
  alignas(64) float sc[16];
  for (int j = 0; j < n; j++) {
    for (int i = 0; i < 16; i++)
      sc[i] = i < k ? tot[k + j * k + i] : 0.0f;
    f_t s = aie::mul(aie::mul(aie::load_v<16>(sc), inv).to_vector<float>(), 1.0f / 48.0f).to_vector<float>(); // / sqrt(2304)
    for (int i = k; i < 16; i++)
      s[i] = -1e30f;
    f_t e = expv(aie::sub(s, bcast(aie::reduce_max(s))));
    f_t p = aie::mul(aie::mul(e, aie::inv(bcast(aie::reduce_add(e)))).to_vector<float>(), inv).to_vector<float>();
    aie::store_v(sc, p);
    aie::accum<accfloat, 8> ss = aie::zeros<accfloat, 8>();
    for (int c = 0; c < ST_CS; c += 8) {
      aie::accum<accfloat, 8> acc = aie::zeros<accfloat, 8>();
      for (int i = 0; i < k; i++)
        acc = aie::mac(acc, aie::accum<accfloat, 8>(aie::load_v<8>(mine(S, i, cnt) + c)).to_vector<float>(),
                       aie::broadcast<float, 8>(sc[i]));
      aie::vector<float, 8> v = acc.to_vector<float>();
      ss = aie::mac(ss, v, v);
      aie::store_v(st->row + j * ST_CS + c, acc.to_vector<bf>());
    }
    st->part[j] = aie::reduce_add(ss.to_vector<float>());
  }
}

// AR3: x's object [every core's out squares (32 x 8 bf16 places: 4 float32) | outputs (groups) |
// weights (groups)]
ST_COLD void row_ar3(const bf *x, state_t *st, const int32_t *cnt) {
  const int n = cnt[12];
  const float *part = reinterpret_cast<const float *>(x);
  const bf *out = x + ST_COLS * ST_CORES * 8;
  const bf *w = out + n * ST_CW;
  for (int j = 0; j < n; j++) {
    float t = 0.0f;
    for (int r = 0; r < ST_COLS * ST_CORES; r++)
      t = t + part[r * 4 + j];
    const float f = scalar_invsqrt(scalar_mul(t, 1.0f / ST_D) + ST_EPS);
    for (int c = 0; c < ST_CS; c += 8) {
      aie::vector<float, 8> v = aie::accum<accfloat, 8>(aie::load_v<8>(mine(out, j, cnt) + c)).to_vector<float>();
      aie::vector<float, 8> wv = aie::accum<accfloat, 8>(aie::load_v<8>(mine(w, j, cnt) + c)).to_vector<float>();
      aie::store_v(st->row + j * ST_CS + c, aie::mul(aie::mul(v, f).to_vector<float>(), wv).to_vector<bf>());
    }
  }
}
} // namespace

extern "C" {

// The counts of phase ph, its word the ph-th of the step's six.
ST_COLD void ST_FN(st_plan)(int32_t *cnt, int32_t ph, int32_t k0, int32_t k1, int32_t k2, int32_t k3, int32_t k4,
                            int32_t k5, int32_t k6, int32_t k7, int32_t k8, int32_t k9, int32_t nprev) {
  const int32_t ks[10] = {k0, k1, k2, k3, k4, k5, k6, k7, k8, k9};
  const int32_t desc = ks[ph];
  cnt[11] = nprev;
  const int kind = desc & 15, flags = (desc >> 4) & 15, groups = (desc >> 8) & 4095, kbs = (desc >> 20) & 255;
  cnt[0] = kind;
  cnt[9] = flags;
  cnt[1] = groups;
  cnt[2] = kind == K_E1 ? 2 * kbs : kbs;
  cnt[3] = 4; // a GEMV's out-group: 32 out, 4 objects
  cnt[4] = 0;
  cnt[5] = 0;
  cnt[8] = 1;
  cnt[10] = kbs;
  cnt[12] = groups;
  if (kind == K_R) {
    cnt[3] = 8; // 32 float32
  } else if (kind == K_T) {
    cnt[1] = 0;
    cnt[5] = 10; // the words (8 objects), the weights (2)
    cnt[8] = cnt[6] == 0;
  } else if (kind >= K_CV) { // a row phase: no weights; begin makes the out
    cnt[1] = 1;
    cnt[2] = 0;
    cnt[3] = kind == K_CV ? 18 : kind == K_AR1 ? 8 : kind == K_AR2 ? 9 * groups + ((flags & F_NORM) ? 1 : 0) : 9 * groups;
  }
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
  else if (kind == K_CV) {
    row_cv(x, st, cnt);
  } else if (kind == K_AR1) {
    row_ar1(x, st, cnt);
  } else if (kind == K_AR2) {
    row_ar2(x, st, cnt);
  } else if (kind == K_AR3) {
    row_ar3(x, st, cnt);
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
    const bool q8 = cnt[9] & F_Q8;
    ex_block(block, x + (q8 ? KQ : KT) * kb, acc, q8);
  } else if (kind == K_E2) {
    if (b == 0)
      zero32(st->acc);
    const bool q8 = cnt[9] & F_Q8;
    ex_block(block, x + (q8 ? KQ : KT) * b, st->acc, q8);
  } else if (kind == K_R) {
    if (b == 0)
      zero32(st->acc);
    r_block(reinterpret_cast<const bf *>(block), x + ST_RK * cnt[6] + ST_RKT * b, st->acc);
  }
}

ST_COLD void ST_FN(st_emit)(float *state, const bf *x, const int32_t *cnt, int32_t o, int32_t q, bf *y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  state_t *st = reinterpret_cast<state_t *>(state);
  const int kind = cnt[0];
  if (kind == K_R) { // 4 of the 32 partial sums as float32
    aie::store_v(reinterpret_cast<float *>(y), aie::load_v<4>(st->acc + 4 * q));
    return;
  }
  if (kind == K_CV) {
    aie::store_v(y, aie::load_v<8>(q < 9 ? st->row + 8 * q : st->row2 + 8 * (q - 9)));
    return;
  }
  if (kind == K_AR1) {
    aie::store_v(reinterpret_cast<float *>(y), aie::load_v<4>(st->part + 4 * q));
    return;
  }
  if (kind == K_AR2 || kind == K_AR3) {
    if (q < 9 * cnt[12])
      aie::store_v(y, aie::load_v<8>(st->row + 8 * q));
    else // AR2 with NORM: the outputs' squares
      aie::store_v(reinterpret_cast<float *>(y), aie::load_v<4>(st->part));
    return;
  }
  if (q == 0) { // the out-group's 32, then its objects
    if (kind == K_E1)
      glu(st, (float)x[cnt[10] * (cnt[9] & F_Q8 ? KQ : KT) + cnt[6]], st->yb);
    else
      out32(st->acc, st->yb);
  }
  aie::store_v(y, aie::load_v<8>(st->yb + 8 * q));
}

void ST_FN(st_xblock)(const bf *xb, float *state, const int32_t *cnt, int32_t b) {}

ST_COLD void ST_FN(st_tail)(float *state, const int32_t *cnt, int32_t q, bf *y) {
  state_t *st = reinterpret_cast<state_t *>(state);
#ifdef ST_ROUTE
  if (cnt[0] == K_T) { // the words (8 objects of 4), then the weights (2 of 8)
    if (q < 8)
      aie::store_v(reinterpret_cast<int32_t *>(y), aie::load_v<4>(st->words + 4 * q));
    else
      aie::store_v(y, aie::load_v<8>(st->wout + 8 * (q - 8)));
    return;
  }
#endif
  aie::store_v(y, aie::zeros<bf, 8>());
}

} // extern "C"
