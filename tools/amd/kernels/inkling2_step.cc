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
//   T   the routing (column 0's core 0): the partial sums added, sigmoid, the top ST_TOP of
//       sigmoid + bias, their weights over their sum times ST_SCALE; out the next command's
//       scratchpad words and the weights (moe_route_sigmoid.cc's)
//
// A core's object out is ST_YO (8) bf16: a GEMV's out-group 4 of them. The row phases take
// cores 1 and 2 of a column 144 of a row's 2304 channels each (the column's 288, core j's at
// 144 (j - 1)); cores 0 (the attention) and 3 (the message gates) send zeros in their place, so
// that a row phase's out is a wide row: a column's 576, the 288 at 144:
//
//   CV  a short convolution of the token (iron_inkling2_ops's ConvStep): x the sum of its rows
//       (kbs of them), the taps by lag, the T - 1 rows before (nprev of them the positions
//       before 0 < P), flag RES a residual added; out y, then x (the cache's row P), 12 objects
//       each
//   AR1 an attention residual's partial sums over the core's channels: each state's squares,
//       each query's dot with each state (states: kbs block states and x; groups queries)
//   AR2 the partial sums added: the states' RMS, the softmax of the queries' scaled dots, the
//       outputs' channels (out n x 12 objects); flag NORM: then each output's partial squares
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
constexpr int ST_B = 6976;     // a weight block's bytes (I4's: codes, e4m3 scales, the rows' factors)
constexpr int ST_KMAX = 3072;  // the in-features a projection takes at most
constexpr int ST_RK = 288;     // R: a column's in-features (2304 / 8)
constexpr int ST_RKT = 96;     // R: a block's
constexpr int ST_COLS = 8;
constexpr int ST_PROG = 2048;  // T: the program's place in x's object (after the partial sums, bf16)
constexpr int ST_YO = 8;       // a core's object out (bf16)
constexpr int ST_D = 2304;     // a row's channels
constexpr int ST_CW = 288;     // a column's
constexpr int ST_CS = 144;     // a row core's (cores 1 and 2)
constexpr int ST_PART = 160;   // AR: a core's partial sums (bf16 places: 80 float32, lanes by state)
constexpr int ST_CORES = 4;
constexpr int ROW_OBJ = ST_CS / ST_YO; // a row's objects out of a row core
#ifndef ST_TAPS
#define ST_TAPS 4
#endif
#ifndef ST_EPS
#define ST_EPS 1e-6f
#endif
enum { K_G = 1, K_E1 = 2, K_E2 = 3, K_R = 4, K_T = 5, K_CV = 6, K_AR1 = 7, K_AR2 = 8, K_AR3 = 9, K_AP = 10, K_AA = 11, K_T2 = 12, K_MG1 = 13, K_MG2 = 14 };
enum { F_GATED = 1, F_Q8 = 2, F_RES = 4, F_NORM = 8, F_DYN = 1 /* AP's */, F_SHARED = 1 /* MG's: one h */ };
using acc_t = aie::accum<accfloat, PR>;
using f_t = aie::vector<float, PR>;

struct state_t {
  alignas(64) float acc[MT];
  alignas(64) float g[MT];
  alignas(64) float u[MT];
  alignas(64) int8_t xq[ST_KMAX];
  alignas(64) bf xs[ST_KMAX / G16];     // x's scales (bf16 values, so the products are bf16's)
  alignas(64) int32_t words[ST_SLOTS];
  alignas(64) bf wout[32];            // T: the weights (8), zeros
  alignas(64) bf rf[MT];              // G: the out-group's rows' factors (I4)
  alignas(64) bf yb[MT];              // an out-group's 32 out (its 4 objects)
  alignas(64) bf row[4 * ST_CS];      // a row phase's out (up to 4 rows of the core's 96)
  alignas(64) bf row2[ST_CS];         // CV: x (the cache's row)
  alignas(64) float part[80];         // AR: partial sums (the states' squares, then each query's dots)
};

inline f_t bcast(float v) { return aie::broadcast<float, PR>(v); }

// a float vector product: nine bf16 products (long code), so one copy for every caller
__attribute__((noinline)) f_t fmul(f_t a, f_t b) { return aie::mul(a, b).to_vector<float>(); }
inline f_t fmul(f_t a, float b) { return fmul(a, bcast(b)); }

// one copy of exp_f32 (always inlined, long) for every caller: a core's program is 16 KB
__attribute__((noinline)) f_t expv(f_t x) { return exp_f32<PR>(acc_t(x)).to_vector<float>(); }
__attribute__((noinline)) f_t sigm(f_t x) { // 1 / (1 + e^-x)
  return aie::inv(aie::add(expv(aie::sub(aie::zeros<float, PR>(), x)), bcast(1.0f)));
}
inline f_t load_f(const bf *p) { return acc_t(aie::load_v<PR>(p)).to_vector<float>(); }

ST_COLD void quant_x(const bf *x, state_t *st, int k) {
  for (int g = 0; g < k / G16; g++) {
    f_t v = load_f(x + g * G16);
    // the scale amax / 127, at least the smallest normal (a group of zeros quantizes to zeros)
    // rounded up to a bf16 (so that no code passes 127)
    f_t m = aie::max(bcast(aie::reduce_max(aie::abs(v))), bcast(1.17549435e-38f));
    aie::set_rounding(aie::rounding_mode::positive_inf);
    aie::vector<bf, 16> sb = acc_t(fmul(m, 1.0f / 127.0f)).to_vector<bf>();
    aie::set_rounding(aie::rounding_mode::conv_even);
    st->xs[g] = sb[0];
    f_t r = fmul(v, aie::inv(acc_t(sb).to_vector<float>()));
    aie::vector<int16_t, 16> qi = aie::to_fixed<int16_t>(r, 0);
    aie::store_v(st->xq + g * G16, qi.pack<int8_t>());
  }
}

// --- the blocks (iron_inkling2_step.py's tile_blocks): 32 out-features by kt in-features, codes
// [kt / 16][4 tiles][16][8] (NV and I4 4 bits, Q8 8), scales [kt / 16][32] bf16 ---
enum { FM_NV = 0, FM_I4 = 1, FM_Q8 = 2 };
constexpr int KQ = KT / 2; // Q8's in-features a block

// a tile's 128 codes (16 in-features by 8 out-features) as int8: NV's twice e2m1, I4's int4, Q8's
// a tile's 16 x 8 codes as int8 (B of the matrix instruction), by form
__attribute__((noinline)) aie::vector<int8_t, 128> tile(const uint8_t *codes, int fm) {
  if (fm == FM_Q8)
    return aie::load_v<128>(reinterpret_cast<const int8_t *>(codes));
  if (fm == FM_I4) // two's complement: unpack sign-extends
    return aie::unpack(aie::load_v<128>(reinterpret_cast<const int4 *>(codes)));
  // e2m1 doubled: sign, max(m, 2 m - 4, 4 m - 16) of the magnitude m
  aie::vector<uint8_t, 128> c = aie::unpack(aie::load_v<128>(reinterpret_cast<const uint4 *>(codes)));
  aie::vector<int8_t, 128> m = aie::vector_cast<int8_t>(aie::bit_and(uint8_t(7), c));
  aie::vector<int8_t, 128> m2 = aie::sub(aie::upshift(m, 1), int8_t(4));
  aie::vector<int8_t, 128> m4 = aie::sub(aie::upshift(m, 2), int8_t(16));
  aie::vector<int8_t, 128> v = aie::max(m, aie::max(m2, m4));
  return aie::select(v, aie::neg(v), aie::ge(c, uint8_t(8)));
}

// c += (the int32 sums v) sx sc: bf16 x bf16 products alone (float x float is nine of them), each
// float split into a bf16 and the bf16 of its rest (16 bits, the sums' and x's scale's exactly)
inline acc_t scale_mac(acc_t c, aie::vector<int32_t, 16> v, aie::vector<bf, 16> sx, aie::vector<bf, 16> sc) {
  acc_t f;
  f.from_vector(aie::to_float(v, 0));
  const aie::vector<bf, 16> fh = f.to_vector<bf>();
  const aie::vector<bf, 16> fl = aie::mac(f, fh, bf(-1.0f)).to_vector<bf>();
  acc_t g = aie::mul(fh, sx);
  g = aie::mac(g, fl, sx);
  const aie::vector<bf, 16> gh = g.to_vector<bf>();
  const aie::vector<bf, 16> gl = aie::mac(g, gh, bf(-1.0f)).to_vector<bf>();
  return aie::mac(aie::mac(c, gh, sc), gl, sc);
}

// acc[0:32] += the block (form fm) times x's in-features from group g0 (x quantized by 16:
// st->xq, st->xs): a group's 4 tiles 4 int8 matrix instructions (x the first of A's four rows),
// their int32 sums times x's scale and the weights' scales. One copy for the 3 forms (a core's
// program is 16 KB; the block's compute hides under its transfer)
__attribute__((noinline)) void acc_block(const uint8_t *block, const state_t *st, float *acc, int g0, int fm) {
#ifdef ST_NOCOMPUTE
  return; // a measurement: the transfers alone
#endif
  const int q8 = fm == FM_Q8;
  const int groups = (q8 ? KQ : KT) / G16;
  const int tb = q8 ? 128 : 64;
  const uint8_t *scales = block + groups * 4 * tb;
  const uint16_t sb = uint16_t((fm == FM_NV ? 119 : 120) << 7);
  const int8_t *xq = st->xq + g0 * G16;
  const bf *xs = st->xs + g0;
  acc_t c0(aie::load_v<16>(acc)), c1(aie::load_v<16>(acc + 16));
  for (int g = 0; g < groups; g++) {
    aie::vector<int8_t, 64> a = aie::zeros<int8_t, 64>();
    a.insert(0, aie::load_v<16>(xq + g * G16));
    const uint8_t *cg = block + g * 4 * tb;
    aie::mmul<4, 16, 8, int8, int8> m0, m1, m2, m3;
    m0.mul(a, tile(cg, fm));
    m1.mul(a, tile(cg + tb, fm));
    m2.mul(a, tile(cg + 2 * tb, fm));
    m3.mul(a, tile(cg + 3 * tb, fm));
    const aie::vector<bf, 16> sx = aie::broadcast<bf, 16>(xs[g]);
    aie::vector<bf, 32> sc;
    if (q8) {
      sc = aie::load_v<32>(reinterpret_cast<const bf *>(scales) + g * MT);
    } else { // e4m3 bytes (positive, normal) as bf16: the code's bits under bf16's exponent bias,
      // NV's halved (its codes doubled)
      aie::vector<uint16_t, 32> u = aie::unpack(aie::load_v<32>(scales + g * MT));
      sc = aie::vector_cast<bf>(aie::add(aie::upshift(u, 4), sb));
    }
    c0 = scale_mac(c0, aie::concat(m0.to_vector<int32_t>().extract<8>(0), m1.to_vector<int32_t>().extract<8>(0)), sx,
                   sc.extract<16>(0));
    c1 = scale_mac(c1, aie::concat(m2.to_vector<int32_t>().extract<8>(0), m3.to_vector<int32_t>().extract<8>(0)), sx,
                   sc.extract<16>(1));
  }
  aie::store_v(acc, c0.to_vector<float>());
  aie::store_v(acc + 16, c1.to_vector<float>());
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

// y = a, times the rows' factors rf (I4) when given: a split into a bf16 and its rest's bf16
ST_COLD void out32(const float *a, bf *y, const bf *rf) {
  for (int i = 0; i < MT; i += PR) {
    acc_t t(aie::load_v<PR>(a + i));
    if (rf) {
      const aie::vector<bf, PR> h = t.to_vector<bf>(), r = aie::load_v<PR>(rf + i);
      t = aie::mac(aie::mul(h, r), aie::mac(t, h, bf(-1.0f)).to_vector<bf>(), r);
    }
    aie::store_v(y + i, t.to_vector<bf>());
  }
}

// cap tanh(x / cap) = cap - 2 cap / (1 + e^(2 x / cap)): k = 2 / cap, the constants given (no
// float division in a core's code: soft float, long)
ST_COLD f_t softcap(f_t x, float k, float cap, float cap2) {
  f_t e = expv(fmul(x, k));
  f_t r = aie::inv(aie::add(e, bcast(1.0f)));
  acc_t t(bcast(cap));
  return aie::msc(t, r, bcast(cap2)).to_vector<float>();
}

// y = the activation of (f g, f u) times w fd: f the expert's gate-up factor, fd its down's (fac:
// the two as bf16 pairs, a bf16 and its rest's), w its routing weight
ST_COLD void glu(const state_t *st, bf w, const bf *fac, bf *y) {
  const f_t f = aie::mac(aie::mul(aie::broadcast<bf, PR>(fac[0]), bf(1.0f)), aie::broadcast<bf, PR>(fac[1]), bf(1.0f))
                    .to_vector<float>();
  const f_t fd = aie::mac(aie::mul(aie::broadcast<bf, PR>(fac[2]), w), aie::broadcast<bf, PR>(fac[3]), w)
                     .to_vector<float>();
  const aie::vector<bf, PR> wd = acc_t(fd).to_vector<bf>();
  for (int i = 0; i < MT; i += PR) {
    f_t gv = fmul(aie::load_v<PR>(st->g + i), f);
    f_t uv = fmul(aie::load_v<PR>(st->u + i), f);
    f_t sg = sigm(gv);
    // the products bf16 x bf16 (native; float x float is nine bf16 products)
    auto b16 = [](f_t v) { return acc_t(v).to_vector<bf>(); };
    aie::vector<bf, 16> a = aie::mul(b16(softcap(gv, 2.0f / ST_GCAP, ST_GCAP, 2.0f * ST_GCAP)), b16(sg)).to_vector<bf>();
    aie::vector<bf, 16> b = aie::mul(b16(softcap(uv, 2.0f / ST_UCAP, ST_UCAP, 2.0f * ST_UCAP)), wd).to_vector<bf>();
    aie::store_v(y + i, aie::mul(a, b).to_vector<bf>());
  }
}

#ifdef ST_ROUTE
// moe_route_sigmoid.cc's routing on the logits, vector work alone (scalar float is soft float,
// long code): s = sigmoid(logit) 16 at a time, the top ST_TOP of s + bias by repeated maxima (ties
// to the lower index), their weights s over their sum times ST_SCALE into st->wout, the words
// into st->words.
alignas(64) static float sv[ST_EXPERTS], pick[ST_EXPERTS];
alignas(64) const int32_t lane_ids[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
ST_COLD void route(const float *logits, const int32_t *program, state_t *st) {
  const bf *bias = reinterpret_cast<const bf *>(program + 4 * ST_SLOTS);
  for (int i = 0; i < ST_EXPERTS; i += 16) {
    f_t s = sigm(aie::load_v<16>(logits + i));
    aie::store_v(sv + i, s);
    aie::store_v(pick + i, aie::add(s, load_f(bias + i)));
  }
  int32_t id[ST_TOP];
  alignas(64) float chosen[16];
  aie::store_v(chosen, aie::zeros<float, 16>());
  for (int t = 0; t < ST_TOP; t++) {
    f_t m = bcast(-1e30f);
    for (int i = 0; i < ST_EXPERTS; i += 16)
      m = aie::max(m, aie::load_v<16>(pick + i));
    const f_t top = bcast(aie::reduce_max(m));
    // the lowest index of the maximum: each block's indexes where it is, the least of them
    aie::vector<int32_t, 16> best = aie::broadcast<int32_t, 16>(ST_EXPERTS);
    for (int i = 0; i < ST_EXPERTS; i += 16)
      best = aie::min(best, aie::select(aie::broadcast<int32_t, 16>(ST_EXPERTS),
                                        aie::add(aie::load_v<16>(lane_ids), i), aie::eq(aie::load_v<16>(pick + i), top)));
    const int at = aie::reduce_min(best);
    id[t] = at;
    chosen[t] = sv[at];
    pick[at] = -1e30f;
  }
  const f_t cv = aie::load_v<16>(chosen);
  const f_t w = fmul(fmul(cv, aie::inv(aie::add(bcast(aie::reduce_add(cv)), bcast(1e-20f)))), ST_SCALE);
  aie::store_v(st->wout, acc_t(w).to_vector<bf>());
  aie::store_v(st->wout + 16, aie::zeros<bf, 16>());
  for (int s = 0; s < ST_SLOTS; s++) {
    const int32_t *p = program + 4 * s;
    const int32_t x = p[0] < 0 ? p[2] : id[p[0]] * p[1] + p[2];
    st->words[s] = x << p[3];
  }
}
#endif

#ifdef ST_ROWS
// --- the row phases: core j's 96 channels (at 96 (j - 1) of the column's 288 in x's rows) -------

inline const bf *mine(const bf *rows, int r, const int32_t *cnt) { return rows + r * ST_CW + ST_CS * (cnt[7] - 1); }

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

inline float dotcs(const bf *a, const bf *b) {
  aie::accum<accfloat, 8> acc = aie::zeros<accfloat, 8>();
  for (int c = 0; c < ST_CS; c += 8)
    acc = aie::mac(acc, aie::load_v<8>(a + c), aie::load_v<8>(b + c));
  return aie::reduce_add(acc.to_vector<float>());
}

// AR1: x's object [states (kbs block states, then x) | queries (groups)]: part = each state's
// squares, then each query's dots with the states
ST_COLD void row_ar1(const bf *x, state_t *st, const int32_t *cnt) {
  const int k = cnt[10] + 1, n = cnt[12];
  for (int i = 0; i < 80; i += 16)
    aie::store_v(st->part + i, aie::zeros<float, 16>());
  for (int i = 0; i < k; i++) {
    st->part[i] = dotcs(mine(x, i, cnt), mine(x, i, cnt));
    for (int j = 0; j < n; j++)
      st->part[16 + 16 * j + i] = dotcs(mine(x, k + j, cnt), mine(x, i, cnt));
  }
}

// AR2: x's object [every core's partial sums (32 x ST_PART) | states]: the outputs' channels.
// Vector work alone (no scalar float: soft float, long code): the states in lanes
ST_COLD void row_ar2(const bf *x, state_t *st, const int32_t *cnt) {
  const int k = cnt[10] + 1, n = cnt[12];
  const float *part = reinterpret_cast<const float *>(x);
  alignas(64) float tot[80];
  for (int i = 0; i < 80; i += 16) {
    f_t v = aie::zeros<float, 16>();
    for (int r = 0; r < ST_COLS * ST_CORES; r++)
      v = aie::add(v, aie::load_v<16>(part + r * (ST_PART / 2) + i));
    aie::store_v(tot + i, v);
  }
  const aie::mask<16> live = aie::mask<16>::from_uint32((1u << k) - 1u);
  // each state's 1 / RMS; a query's scores its dots times them / sqrt(2304), the states past k out
  const f_t inv = aie::invsqrt(aie::add(fmul(aie::load_v<16>(tot), 1.0f / ST_D), bcast(1e-6f)));
  const bf *S = x + ST_COLS * ST_CORES * ST_PART;
  const f_t inv48 = fmul(inv, 1.0f / 48.0f);
  alignas(64) bf sc[16];
  for (int j = 0; j < n; j++) {
    f_t s = fmul(aie::load_v<16>(tot + 16 + 16 * j), inv48);
    s = aie::select(bcast(-1e30f), s, live);
    f_t e = expv(aie::sub(s, bcast(aie::reduce_max(s))));
    // the weights a state's 1 / RMS folded in, bf16 (the mix bf16 x bf16 into float sums)
    aie::store_v(sc, aie::mul(e, aie::mul(inv, aie::inv(bcast(aie::reduce_add(e)))).to_vector<float>()).to_vector<bf>());
    aie::accum<accfloat, 8> ss = aie::zeros<accfloat, 8>();
    for (int c = 0; c < ST_CS; c += 8) {
      aie::accum<accfloat, 8> acc = aie::zeros<accfloat, 8>();
      for (int i = 0; i < k; i++)
        acc = aie::mac(acc, aie::load_v<8>(mine(S, i, cnt) + c), aie::broadcast<bf, 8>(sc[i]));
      aie::vector<bf, 8> v = acc.to_vector<bf>();
      ss = aie::mac(ss, v, v);
      aie::store_v(st->row + j * ST_CS + c, v);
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
    const aie::vector<bf, 8> fb = aie::broadcast<bf, 8>((bf)f);
    for (int c = 0; c < ST_CS; c += 8) { // (x w) f: the weights bf16 x bf16, then f in bf16
      aie::vector<bf, 8> xw = aie::mul(aie::load_v<8>(mine(out, j, cnt) + c), aie::load_v<8>(mine(w, j, cnt) + c)).to_vector<bf>();
      aie::store_v(st->row + j * ST_CS + c, aie::mul(xw, fb).to_vector<bf>());
    }
  }
}
#endif // ST_ROWS


#ifdef ST_GATE
// --- the message gates (column c's core 3: the column's 288 channels) --------------------------
//
// Inkling2LoopMessageGate, (1 - tanh(F r)) h + tanh(G r) m, r = down [h / rms h, m / rms m],
// for n gates (groups) at once:
//   MG1  x [h rows (n) | m rows (n)], then the downs' rows by channel (each gate's h part's 288
//        rows of the rank's 64, then its m part's) in objects; out the partial products of the
//        raw rows and their squares (400 float32: rh (3 x 64), rm, the squares h, m by gate)
//   MG2  x [the 8 columns' MG1 outs | h rows | m rows], then F's and G's rows by rank (each
//        gate's F (64 x 288), then G) in objects; out the gated rows (n), then their squares
constexpr int MG_C = ST_CW, MG_R = 64, MG_OUT = 400;
struct mg_t {
  alignas(64) float rh[3][MG_R];
  alignas(64) float rm[3][MG_R];
  alignas(64) float sq[16];        // MG1: h's squares (0..2), m's (8..10); MG2: the outs'
  alignas(64) bf h[3][MG_C];
  alignas(64) bf m[3][MG_C];
  alignas(64) bf r[3][MG_R];
  alignas(64) float f[3][MG_C];
  alignas(64) float g[3][MG_C];
  int32_t gate, part, k, c;        // MG2: the stream's place
};
static mg_t mg;

// x [h rows (hr: n, or 1 the gates share) | m rows (n)]
ST_COLD void mg_rows(const bf *x, int n, int hr) {
  for (int j = 0; j < n; j++)
    for (int c = 0; c < MG_C; c += 16) {
      aie::store_v(mg.h[j] + c, aie::load_v<16>(x + (hr == 1 ? 0 : j) * MG_C + c));
      aie::store_v(mg.m[j] + c, aie::load_v<16>(x + (hr + j) * MG_C + c));
    }
}

ST_COLD void mg1_begin(const bf *x, int n, int hr) {
  mg_rows(x, n, hr);
  aie::store_v(mg.sq, aie::zeros<float, 16>());
  for (int j = 0; j < 3; j++)
    for (int k = 0; k < MG_R; k += 16) {
      aie::store_v(mg.rh[j] + k, aie::zeros<float, 16>());
      aie::store_v(mg.rm[j] + k, aie::zeros<float, 16>());
    }
  for (int j = 0; j < n; j++) {
    aie::accum<accfloat, 16> a = aie::zeros<accfloat, 16>(), b = aie::zeros<accfloat, 16>();
    for (int c = 0; c < MG_C; c += 16) {
      const aie::vector<bf, 16> hv = aie::load_v<16>(mg.h[j] + c), mv = aie::load_v<16>(mg.m[j] + c);
      a = aie::mac(a, hv, hv);
      b = aie::mac(b, mv, mv);
    }
    mg.sq[j] = aie::reduce_add(a.to_vector<float>());
    mg.sq[8 + j] = aie::reduce_add(b.to_vector<float>());
  }
}

// the downs' rows 128 b .. (a row a channel's 64)
ST_COLD void mg1_rows(const bf *xb, int b, int n) {
  for (int i = 0; i < ST_XO / MG_R; i++) {
    const int R = b * (ST_XO / MG_R) + i;
    const int j = R / (2 * MG_C);
    if (j >= n)
      break;
    const int rem = R - j * 2 * MG_C, part = rem >= MG_C, c = rem - part * MG_C;
    const bf s = part ? mg.m[j][c] : mg.h[j][c];
    float *acc = part ? mg.rm[j] : mg.rh[j];
    for (int k = 0; k < MG_R; k += 16)
      aie::store_v(acc + k, aie::mac(acc_t(aie::load_v<16>(acc + k)), aie::load_v<16>(xb + i * MG_R + k), s).to_vector<float>());
  }
}

ST_COLD void mg2_begin(const bf *x, int n, int hr) {
  const float *part = reinterpret_cast<const float *>(x);
  alignas(64) float tot[MG_OUT];
  for (int i = 0; i < MG_OUT; i += 16) {
    f_t v = aie::zeros<float, 16>();
    for (int l = 0; l < ST_COLS; l++)
      v = aie::add(v, aie::load_v<16>(part + l * MG_OUT + i));
    aie::store_v(tot + i, v);
  }
  // 1 / rms of h (lanes 0..2) and of m (8..10)
  const f_t inv = aie::invsqrt(aie::add(fmul(aie::load_v<16>(tot + 2 * 3 * MG_R), 1.0f / ST_D), bcast(ST_EPS)));
  alignas(64) float iv[16];
  aie::store_v(iv, inv);
  for (int j = 0; j < n; j++)
    for (int k = 0; k < MG_R; k += 16)
      aie::store_v(mg.r[j] + k, acc_t(aie::add(fmul(aie::load_v<16>(tot + j * MG_R + k), iv[j]),
                                               fmul(aie::load_v<16>(tot + 3 * MG_R + j * MG_R + k), iv[8 + j])))
                                    .to_vector<bf>());
  mg_rows(x + 2 * ST_COLS * MG_OUT, n, hr);
  for (int j = 0; j < 3; j++)
    for (int c = 0; c < MG_C; c += 16) {
      aie::store_v(mg.f[j] + c, aie::zeros<float, 16>());
      aie::store_v(mg.g[j] + c, aie::zeros<float, 16>());
    }
  mg.gate = mg.part = mg.k = mg.c = 0;
}

// F's and G's rows by rank, 16 channels a vector
ST_COLD void mg2_rows(const bf *xb, int n) {
  for (int i = 0; i < ST_XO && mg.gate < n; i += 16) {
    float *acc = (mg.part ? mg.g[mg.gate] : mg.f[mg.gate]) + mg.c;
    aie::store_v(acc, aie::mac(acc_t(aie::load_v<16>(acc)), aie::load_v<16>(xb + i), mg.r[mg.gate][mg.k]).to_vector<float>());
    if ((mg.c += 16) == MG_C) {
      mg.c = 0;
      if (++mg.k == MG_R) {
        mg.k = 0;
        if (++mg.part == 2) {
          mg.part = 0;
          mg.gate++;
        }
      }
    }
  }
}

// y = (1 - tanh f) h + tanh(g) m = 2 a h + (1 - 2 b) m, a = 1 / (1 + e^2f), b likewise of g;
// into mg.h, the squares into mg.sq
ST_COLD void mg2_end(int n) {
  aie::store_v(mg.sq, aie::zeros<float, 16>());
  for (int j = 0; j < n; j++) {
    aie::accum<accfloat, 16> ss = aie::zeros<accfloat, 16>();
    for (int c = 0; c < MG_C; c += 16) {
      const f_t a = aie::inv(aie::add(expv(fmul(aie::load_v<16>(mg.f[j] + c), 2.0f)), bcast(1.0f)));
      const f_t b = aie::inv(aie::add(expv(fmul(aie::load_v<16>(mg.g[j] + c), 2.0f)), bcast(1.0f)));
      const f_t y = aie::add(fmul(fmul(a, 2.0f), load_f(mg.h[j] + c)),
                             fmul(aie::sub(bcast(1.0f), fmul(b, 2.0f)), load_f(mg.m[j] + c)));
      const aie::vector<bf, 16> yb = acc_t(y).to_vector<bf>();
      aie::store_v(mg.h[j] + c, yb);
      ss = aie::mac(ss, yb, yb);
    }
    mg.sq[j] = aie::reduce_add(ss.to_vector<float>());
  }
}
#endif // ST_GATE
#ifdef ST_HEAD
// --- the attention of a key-value group (core 0 of column c: group c, its query heads 3c ..) ---
//
// AP  the group's inputs made ready: x's object [q (3 x 128) | r (3 x 16) | k | v (the
//     projections') | the convolution's dynamic taps (k's 4, v's 4; flag DYN, else zeros) |
//     q's clip scales | r's | the taps (4 lags x [k | v], the residual and 1 / sqrt(K + 1) in)
//     | the log scaling (its first) | the rows before (3 x [k | v], the oldest first)], then the
//     relative logits' projection (16 x 1024) in 2 objects. Out (tail objects; the other cores'
//     zeros beside core 0's) q' and
//     the heads' relative bias (Inkling2LoopScaledL2Clip, times the log scaling), the cache's
//     row (k clipped, v unit-normed) and the convolution's (k and v as they came)
// AA  the attention (kernels/inkling2_attn.cc's): x [q' | rel | sinks (8) | the log scaling
//     (its first: scores and bias times it, as q's and r's in the reference) | the output gate
//     (3 x 128: o times its sigmoid)], then the cache's
//     rows in objects of 32 (a row a group's key and value); out o (3 x 128)
#ifndef ST_QKCLIP
#define ST_QKCLIP 22.627416997969522f
#endif
#ifndef ST_RELCLIP
#define ST_RELCLIP 8.0f
#endif
#ifndef ST_DYNS
#define ST_DYNS 0.33333333f // 1 / sqrt(2 K + 1): a dynamic convolution's scale
#endif
constexpr int AT_D = 128, AT_R = 3, AT_E = 1024, AT_TOK = ST_XO / (2 * AT_D), AT_PX = ST_XO / 16;
constexpr int AP_Q = 0, AP_R = 384, AP_K = 432, AP_DYN = 688, AP_QS = 704, AP_RS = 1088, AP_TAP = 1136, AP_LS = 2160,
              AP_WIN = 2176;
constexpr int AO_REL = AT_R * AT_D, AO_KV = AO_REL + AT_R * AT_E, AO_RAW = AO_KV + 2 * AT_D, AO_N = AO_RAW + 2 * AT_D;
constexpr int AA_O = 3584; // AA's out in at.o (after q', rel and the sinks)
struct at_t {
  alignas(64) bf o[AA_O + 2 * AT_R * AT_D]; // AP: q' rel and the rows (AO_N); AA: q' rel sinks, then o, gate
  alignas(64) bf r[64];
  alignas(64) float m[16], l[16];
  alignas(64) bf p[AT_TOK];  // a head's probabilities of the chunk (bf16: the values' products)
  alignas(64) float ls[16], sc[16]; // the log scaling, and it over sqrt(128)
  alignas(64) float acc[AT_R][AT_D];
  alignas(64) float kv[2 * AT_D];
  int32_t base;
};
static at_t at;

// y = x (times scale) times min(thr / |x|, 1) times ls: a head of n (16 or 128)
ST_COLD void at_clip(const bf *x, const bf *scale, int n, float thr, bf *y) {
  alignas(64) float v[AT_D];
  aie::accum<accfloat, 16> ss = aie::zeros<accfloat, 16>();
  for (int i = 0; i < n; i += 16) {
    acc_t t = aie::mul(aie::load_v<16>(x + i), scale ? aie::load_v<16>(scale + i) : aie::broadcast<bf, 16>(bf(1.0f)));
    aie::store_v(v + i, t.to_vector<float>());
    const aie::vector<bf, 16> b = t.to_vector<bf>();
    ss = aie::mac(ss, b, b);
  }
  f_t f = fmul(aie::invsqrt(bcast(aie::reduce_add(ss.to_vector<float>()))), thr);
  f = aie::min(f, bcast(1.0f));
  for (int i = 0; i < n; i += 16)
    aie::store_v(y + i, acc_t(fmul(aie::load_v<16>(v + i), f)).to_vector<bf>());
}

ST_COLD void ap_begin(const bf *x, const int32_t *cnt) {
#ifdef ST_APDBG
  for (int i = 0; i < AO_N; i += 16) // a measurement: x as it came
    aie::store_v(at.o + i, aie::load_v<16>(x + i));
  return;
#endif
  for (int h = 0; h < AT_R; h++) {
    at_clip(x + AP_Q + h * AT_D, x + AP_QS + h * AT_D, AT_D, ST_QKCLIP, at.o + h * AT_D);
    at_clip(x + AP_R + h * 16, x + AP_RS + h * 16, 16, ST_RELCLIP, at.r + h * 16);
  }
  // the convolution of k and v (side by side in x and in every row)
  const int nprev = cnt[11], miss = 3 - nprev;
  const bf *win = x + AP_WIN;
  for (int c = 0; c < 2 * AT_D; c += 16) {
    const aie::vector<bf, 16> xr = aie::load_v<16>(x + AP_K + c);
    aie::store_v(at.o + AO_RAW + c, xr);
    acc_t a = aie::mul(xr, aie::load_v<16>(x + AP_TAP + c));
    acc_t d = aie::mul(xr, aie::broadcast<bf, 16>(x[AP_DYN + (c < AT_D ? 0 : 4)]));
    for (int lag = 1; lag < 4; lag++) {
      const int j = 3 - lag;
      if (j < miss)
        continue;
      const aie::vector<bf, 16> w = aie::load_v<16>(win + (j - miss) * 2 * AT_D + c);
      a = aie::mac(a, w, aie::load_v<16>(x + AP_TAP + lag * 2 * AT_D + c));
      d = aie::mac(d, w, aie::broadcast<bf, 16>(x[AP_DYN + (c < AT_D ? 0 : 4) + lag]));
    }
    if (cnt[9] & F_DYN)
      a = aie::mac(a, d.to_vector<bf>(), bf(ST_DYNS));
    aie::store_v(at.kv + c, a.to_vector<float>());
  }
  // k clipped, v unit-normed
  alignas(64) bf kb[2 * AT_D];
  for (int c = 0; c < 2 * AT_D; c += 16)
    aie::store_v(kb + c, acc_t(aie::load_v<16>(at.kv + c)).to_vector<bf>());
  at_clip(kb, nullptr, AT_D, ST_QKCLIP, at.o + AO_KV);
  aie::accum<accfloat, 16> ss = aie::zeros<accfloat, 16>();
  for (int c = AT_D; c < 2 * AT_D; c += 16) {
    const aie::vector<bf, 16> b = aie::load_v<16>(kb + c);
    ss = aie::mac(ss, b, b);
  }
  const f_t f = aie::invsqrt(aie::add(fmul(bcast(aie::reduce_add(ss.to_vector<float>())), 1.0f / AT_D),
                                      bcast(ST_EPS)));
  for (int c = AT_D; c < 2 * AT_D; c += 16)
    aie::store_v(at.o + AO_KV + c, acc_t(fmul(aie::load_v<16>(at.kv + c), f)).to_vector<bf>());
}

// the relative logits of distances 512 b .. (x: the projection's 16 rows of them)
ST_COLD void ap_proj(const bf *xb, int b) {
  for (int h = 0; h < AT_R; h++)
    for (int d = 0; d < AT_PX; d += 16) {
      acc_t a = aie::zeros<accfloat, 16>();
      for (int i = 0; i < 16; i++)
        a = aie::mac(a, aie::load_v<16>(xb + i * AT_PX + d), at.r[h * 16 + i]);
      aie::store_v(at.o + AO_REL + h * AT_E + b * AT_PX + d, a.to_vector<bf>());
    }
}


ST_COLD void aa_begin(const bf *x, const int32_t *cnt) {
  for (int i = 0; i < AO_KV + 16; i += 16)
    aie::store_v(at.o + i, aie::load_v<16>(x + i));
  for (int i = 0; i < AT_R * AT_D; i += 16) // the output gate's (after o's place)
    aie::store_v(at.o + AA_O + AT_R * AT_D + i, aie::load_v<16>(x + AO_KV + 16 + i));
  aie::store_v(at.m, bcast(-1e30f));
  aie::store_v(at.l, aie::zeros<float, 16>());
  for (int h = 0; h < AT_R; h++)
    for (int d = 0; d < AT_D; d += 16)
      aie::store_v(at.acc[h] + d, aie::zeros<float, 16>());
  at.base = cnt[14] - 1;
  const f_t ls = bcast((float)at.o[AO_KV + 8]); // the log scaling (q's and r's: the scores' and the bias's)
  aie::store_v(at.ls, ls);
  aie::store_v(at.sc, fmul(ls, 0.08838834764831845f));
}

// chunk c's keys and values (32 rows of a key and a value): the scores in vectors (scalar float
// is soft float: slow and long)
ST_COLD void aa_chunk(const bf *k, int c) {
  const bf *rel = at.o + AO_REL;
  const f_t ls = aie::load_v<16>(at.ls), sc = aie::load_v<16>(at.sc);
  const int32_t first = c * AT_TOK;
  alignas(64) float s[AT_TOK];
  alignas(64) bf bias[AT_TOK];
  for (int h = 0; h < AT_R; h++) {
    const bf *qh = at.o + h * AT_D;
    for (int t = 0; t < AT_TOK; t++) {
      aie::accum<accfloat, 32> a = aie::zeros<accfloat, 32>();
      for (int d = 0; d < AT_D; d += 32)
        a = aie::mac(a, aie::load_v<32>(qh + d), aie::load_v<32>(k + t * 2 * AT_D + d));
      s[t] = aie::reduce_add(a.to_vector<float>());
      const int32_t dist = at.base - first - t;
      bias[t] = dist < 0 ? bf(-1e30f) : dist < AT_E ? rel[h * AT_E + dist] : bf(0.0f);
    }
    f_t mx = bcast(at.m[h]);
    for (int t = 0; t < AT_TOK; t += 16) { // s = (s / sqrt(128) + bias) ls, the keys past the last out
      f_t b = load_f(bias + t);
      f_t v = aie::add(fmul(aie::load_v<16>(s + t), sc), fmul(b, ls));
      v = aie::select(v, bcast(-1e30f), aie::lt(b, bcast(-1e29f)));
      aie::store_v(s + t, v);
      mx = aie::max(mx, v);
    }
    const f_t mn = bcast(aie::reduce_max(mx));
    const f_t alpha = expv(aie::sub(bcast(at.m[h]), mn));
    acc_t sum = aie::zeros<accfloat, 16>();
    for (int t = 0; t < AT_TOK; t += 16) {
      f_t e = expv(aie::sub(aie::load_v<16>(s + t), mn));
      aie::store_v(at.p + t, acc_t(e).to_vector<bf>());
      sum = aie::add(sum, e);
    }
    at.l[h] = aie::add(fmul(bcast(at.l[h]), alpha), bcast(aie::reduce_add(sum.to_vector<float>())))[0];
    at.m[h] = mn[0];
    for (int d = 0; d < AT_D; d += 16) {
      acc_t a(fmul(aie::load_v<16>(at.acc[h] + d), alpha));
      for (int t = 0; t < AT_TOK; t++)
        a = aie::mac(a, aie::load_v<16>(k + t * 2 * AT_D + AT_D + d), at.p[t]);
      aie::store_v(at.acc[h] + d, a.to_vector<float>());
    }
  }
}

// o = acc / (l + the sink's share), rescaled to the max with the sink
ST_COLD void aa_end() {
  const bf *sinks = at.o + AO_KV;
  alignas(64) float ml[16];
  aie::store_v(ml, aie::load_v<16>(at.m));
  for (int h = 0; h < AT_R; h++)
    ml[8 + h] = (float)sinks[h];
  // lanes 0..2 the heads' maxima, 8..10 their sinks: each less the larger of the two, exp'd once
  const f_t mv = aie::load_v<16>(ml);
  const f_t mf = aie::max(mv, aie::shuffle_down_rotate(mv, 8));
  alignas(64) float ev[16];
  aie::store_v(ev, expv(aie::sub(mv, aie::select(mf, aie::shuffle_down_rotate(mf, 8), aie::mask<16>::from_uint32(0xff00u)))));
  for (int h = 0; h < AT_R; h++) {
    const f_t a = bcast(ev[h]);
    const f_t z = aie::add(fmul(a, at.l[h]), bcast(ev[8 + h]));
    const f_t f = fmul(a, aie::inv(z));
    for (int d = 0; d < AT_D; d += 16)
      aie::store_v(at.o + AA_O + h * AT_D + d,
                   acc_t(fmul(fmul(aie::load_v<16>(at.acc[h] + d), f),
                              sigm(load_f(at.o + AA_O + AT_R * AT_D + h * AT_D + d)))).to_vector<bf>());
  }
}
#endif // ST_HEAD
} // namespace

extern "C" {

// The counts of phase ph, its word the ph-th of the step's six.
ST_COLD void ST_FN(st_plan)(int32_t *cnt, int32_t ph, const int32_t *ks, int32_t nprev, int32_t nvalid, int32_t nkv) {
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
  if (kind == K_AP || kind == K_AA) { // core 0 works; the others take x's objects (a broadcast), send zeros
    cnt[1] = 0;
    cnt[4] = kind == K_AP ? 2 : nkv;
    cnt[5] = kind == K_AP ? (3 * 128 + 3 * 1024 + 4 * 128) / 8 : 3 * 128 / 8; // q' rel rows, or o
    cnt[14] = nvalid;
  } else if (kind == K_R) {
    cnt[3] = 8; // 32 float32
  } else if (kind == K_MG1 || kind == K_MG2) { // core 2 works; the others take x's objects, send zeros
    cnt[1] = 0;
    cnt[4] = (groups * 2 * 64 * 288 + 8191) / 8192;
    cnt[5] = kind == K_MG1 ? 400 / 4 : groups * 288 / 8 + 1;
  } else if (kind == K_T || kind == K_T2) {
    cnt[1] = 0;
    cnt[5] = 10; // the words (8 objects), the weights (2)
    cnt[8] = cnt[6] == 0;
  } else if (kind >= K_CV) { // a row phase: no weights; begin makes the out
    cnt[1] = 1;
    cnt[2] = 0;
    cnt[3] = kind == K_CV ? 2 * ROW_OBJ
           : kind == K_AR1 ? 20
           : kind == K_AR2 ? ROW_OBJ * groups + ((flags & F_NORM) ? 1 : 0)
                           : ROW_OBJ * groups;
  }
}

ST_COLD void ST_FN(st_begin)(bf *x, float *state, const int32_t *cnt) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  state_t *st = reinterpret_cast<state_t *>(state);
  const int kind = cnt[0];
  if (kind == K_G || kind == K_E1 || kind == K_E2) {
    const int k = cnt[10] * ((cnt[9] & F_Q8) ? KQ : KT);
    quant_x(x, st, k);
  }
#ifdef ST_HEAD
  else if (kind == K_T2) { // T's out (its core's region) again, to send it first in each object
    for (int i = 0; i < 64; i += 16)
      aie::store_v(reinterpret_cast<bf *>(st->words) + i, aie::load_v<16>(x + i));
    aie::store_v(st->wout, aie::load_v<16>(x + 64));
  } else if (kind == K_AP) {
    ap_begin(x, cnt);
  } else if (kind == K_AA) {
    aa_begin(x, cnt);
  }
#endif
#ifdef ST_GATE
  else if (kind == K_MG1) {
    mg1_begin(x, cnt[12], (cnt[9] & F_SHARED) ? 1 : cnt[12]);
  } else if (kind == K_MG2) {
    mg2_begin(x, cnt[12], (cnt[9] & F_SHARED) ? 1 : cnt[12]);
  }
#endif
#ifdef ST_ROWS
  else if (kind == K_CV) {
    row_cv(x, st, cnt);
  } else if (kind == K_AR1) {
    row_ar1(x, st, cnt);
  } else if (kind == K_AR2) {
    row_ar2(x, st, cnt);
  } else if (kind == K_AR3) {
    row_ar3(x, st, cnt);
  }
#endif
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
  const int fm = kind == K_G ? FM_I4 : (cnt[9] & F_Q8) ? FM_Q8 : FM_NV;
  const int gpb = (fm == FM_Q8 ? KQ : KT) / G16; // groups a block
  if (kind == K_R) {
    if (b == 0)
      zero32(st->acc);
    r_block(reinterpret_cast<const bf *>(block), x + ST_RK * cnt[6] + ST_RKT * b, st->acc);
    return;
  }
  const bool up = kind == K_E1 && b >= kbs;
  const int kb = up ? b - kbs : b;
  float *acc = kind == K_E1 ? (up ? st->u : st->g) : st->acc;
  if (kb == 0)
    zero32(acc);
  acc_block(block, st, acc, kb * gpb, fm);
  if (kind == K_G && kb == kbs - 1) // the rows' factors (every block of the out-group has them)
    aie::store_v(st->rf, aie::load_v<MT>(reinterpret_cast<const bf *>(block + gpb * (4 * 64 + MT))));
}

ST_COLD void ST_FN(st_emit)(float *state, const bf *x, const int32_t *cnt, int32_t o, int32_t q, bf *y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  state_t *st = reinterpret_cast<state_t *>(state);
  const int kind = cnt[0];
  if (kind == K_R) { // 4 of the 32 partial sums as float32
    aie::store_v(reinterpret_cast<float *>(y), aie::load_v<4>(st->acc + 4 * q));
    return;
  }
  if (kind >= K_CV) {
#ifdef ST_ROWS
    if (kind == K_CV)
      aie::store_v(y, aie::load_v<8>(q < ROW_OBJ ? st->row + 8 * q : st->row2 + 8 * (q - ROW_OBJ)));
    else if (kind == K_AR1)
      aie::store_v(reinterpret_cast<float *>(y), aie::load_v<4>(st->part + 4 * q));
    else if (q < ROW_OBJ * cnt[12])
      aie::store_v(y, aie::load_v<8>(st->row + 8 * q));
    else // AR2 with NORM: the outputs' squares
      aie::store_v(reinterpret_cast<float *>(y), aie::load_v<4>(st->part));
#else
    aie::store_v(y, aie::zeros<bf, 8>()); // core 0: zeros in the wide row's place (and the sums')
#endif
    return;
  }
  if (q == 0) { // the out-group's 32, then its objects
    if (kind == K_E1) { // x: x, T's weights out (16), the column's expert's factors (4)
      const bf *rw = x + cnt[10] * (cnt[9] & F_Q8 ? KQ : KT);
      glu(st, rw[cnt[6]], rw + 16, st->yb);
    } else {
      out32(st->acc, st->yb, kind == K_G ? st->rf : nullptr);
    }
  }
  aie::store_v(y, aie::load_v<8>(st->yb + 8 * q));
}

void ST_FN(st_xblock)(const bf *xb, float *state, const int32_t *cnt, int32_t b) {
  aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef ST_GATE
  if (cnt[0] == K_MG1)
    mg1_rows(xb, b, cnt[12]);
  else if (cnt[0] == K_MG2)
    mg2_rows(xb, cnt[12]);
#endif
#ifdef ST_HEAD
  if (cnt[0] == K_AP)
    ap_proj(xb, b);
  else if (cnt[0] == K_AA)
    aa_chunk(xb, b);
#endif
}



ST_COLD void ST_FN(st_tail)(float *state, const int32_t *cnt, int32_t q, bf *y) {
  state_t *st = reinterpret_cast<state_t *>(state);
#ifdef ST_GATE
  if (cnt[0] == K_MG1) { // rh, rm, the squares (4 float32 an object)
    aie::store_v(reinterpret_cast<float *>(y), aie::load_v<4>(mg.rh[0] + 4 * q));
    return;
  }
  if (cnt[0] == K_MG2) { // the gated rows (8 bf16 an object), then their squares
    const int n = cnt[12];
    if (q == 0)
      mg2_end(n);
    if (q < n * 36)
      aie::store_v(y, aie::load_v<8>(mg.h[0] + 8 * q));
    else
      aie::store_v(reinterpret_cast<float *>(y), aie::load_v<4>(mg.sq));
    return;
  }
#endif
#ifdef ST_HEAD
  if (cnt[0] == K_AP || cnt[0] == K_AA) { // core 0's values (the other cores send zeros beside them)
    aie::set_rounding(aie::rounding_mode::conv_even);
    if (cnt[0] == K_AA && q == 0)
      aa_end();
    aie::store_v(y, aie::load_v<8>(at.o + (cnt[0] == K_AA ? AA_O : 0) + 8 * q));
    return;
  }
#endif
#if defined(ST_ROUTE) || defined(ST_HEAD)
#ifdef ST_ROUTE
  if (cnt[0] == K_T) {
#else
  if (cnt[0] == K_T2) {
#endif
    // the words (8 objects of 4), then the weights (2 of 8)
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
