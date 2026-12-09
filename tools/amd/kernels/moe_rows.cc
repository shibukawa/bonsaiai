//===- moe_rows.cc - a mixture of experts' prompt rows on q4nx ----*- C++ -*-===//
//
// The experts of a prompt chunk's mixture-of-experts layer (tools/amd/iron_moep.py):
// every expert's weights stream through the cores once, and each expert's rows
// (the chunk's tokens the host routed to it, sorted by expert) run through its
// blocks as they pass. How many rows an expert has is data (counts, the first
// objects on the x channel), so the cores loop over it; the streams themselves
// are static (8 rows a token, whatever the routing).
//
//   gate and up: a core keeps one strip (16 out-features) of a block's 32, of the
//     gate and of the up, for up to MOE_CAP rows of an expert, and writes
//     silu(g) u for each row once the expert's k-blocks have passed (moe_gu_glu);
//     two cores share each block, a strip each (moe_gu_*)
//   down: a core takes one 32-out-feature block of both k-blocks of an expert
//     at a time, and writes it for each of the expert's rows (moe_rows_down)
//===----------------------------------------------------------------------===//

#include "q4nx.h"
#include "common/activations.h"

#ifndef MOE_CAP
#define MOE_CAP 256
#endif

constexpr int KT = 256; // in-features a block
constexpr int MT = 32;  // out-features a block, and a core's
constexpr int CAP = MOE_CAP;

using block_t = q4nx_block<MT, KT>;

#ifdef KQ_BITS
// the experts' tables in q2k or q3k (kq.h) in place of q4nx: the down's strips and the gate-up's
// tiles (MOE_SB) take kq's; the rows' own forms (moe_gu_acc, moe_rows_down) are q4nx's alone
#include "kq.h"
#endif

namespace {
// q4nx_accumulate (q4nx.h) for two rows of x at once: the codes are expanded to bf16 once and
// multiply both, in the same order as two calls would (the same sums, the same roundings).
template <int M, int N>
inline void q4nx_accumulate2(const q4nx_block<M, N> *A, const bf16 *B0, const bf16 *B1,
                             float *c0, float *c1, const bf16 *s0, const bf16 *s1) {
  constexpr int pr = 16;
  const uint4 *qs_ptr = A->qs;
  AIE_LOOP_RANGE(M / pr, M / pr)
  for (int row = 0; row < M; row += pr) {
    aie::accum<accfloat, pr> acc0, acc1;
    acc0.from_vector(aie::load_v<pr>(c0 + row));
    acc1.from_vector(aie::load_v<pr>(c1 + row));
    uint32_t sm = row;
    AIE_LOOP_RANGE(N / 32, N / 32)
    for (int sub = 0; sub < N / 32; sub++) {
      aie::vector<bf16, 32> b0 = aie::load_v<32>(B0 + 32 * sub);
      aie::vector<bf16, 32> b1 = aie::load_v<32>(B1 + 32 * sub);
      aie::vector<bf16, pr> scales = aie::load_v<pr>(A->scales + sm);
      aie::vector<bf16, pr> mins = aie::load_v<pr>(A->mins + sm);
      sm += M;
      aie::vector<bf16, pr * 8> cc[4];
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
        aie::vector<uint4, pr * 8> q = aie::load_v<pr * 8>(qs_ptr);
        qs_ptr += pr * 4;
        aie::accum<accfloat, pr * 8> f;
        f.from_vector(aie::to_float(q, 0));
        cc[sv] = f.template to_vector<bf16>();
      }
      aie::accum<accfloat, pr> t0 = aie::mul(cc[0].extract<pr>(0), b0.get(0));
      aie::accum<accfloat, pr> t1 = aie::mul(cc[0].extract<pr>(0), b1.get(0));
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) {
          if (sv == 0 && k == 0)
            continue;
          t0 = aie::mac(t0, cc[sv].extract<pr>(k), b0.get(sv * 8 + k));
          t1 = aie::mac(t1, cc[sv].extract<pr>(k), b1.get(sv * 8 + k));
        }
      }
      acc0 = aie::mac(acc0, t0.template to_vector<bf16>(), scales);
      acc0 = aie::mac(acc0, mins, s0[sub]);
      acc1 = aie::mac(acc1, t1.template to_vector<bf16>(), scales);
      acc1 = aie::mac(acc1, mins, s1[sub]);
    }
    aie::store_v(c0 + row, acc0.template to_vector<float>());
    aie::store_v(c1 + row, acc1.template to_vector<float>());
  }
}

// q4nx_accumulate (q4nx.h) on strip h of the block (its out-features 16 h .. 16 h + 15) for R
// rows of x (1 or 2) at once: the same sums and roundings as q4nx_accumulate on that strip.
template <int R, int M, int N>
inline void q4nx_strip(const q4nx_block<M, N> *A, int h, const bf16 *const *B, float *const *c,
                       const bf16 *const *s) {
  constexpr int pr = 16;
  const int row = h * pr;
  const uint4 *qs_ptr = A->qs + h * (N / 32) * 4 * (pr * 4);
  aie::accum<accfloat, pr> acc[R];
#pragma clang loop unroll(full)
  for (int i = 0; i < R; i++)
    acc[i].from_vector(aie::load_v<pr>(c[i] + row));
  uint32_t sm = row;
  AIE_LOOP_RANGE(N / 32, N / 32)
  for (int sub = 0; sub < N / 32; sub++) {
    aie::vector<bf16, 32> b[R];
#pragma clang loop unroll(full)
    for (int i = 0; i < R; i++)
      b[i] = aie::load_v<32>(B[i] + 32 * sub);
    aie::vector<bf16, pr> scales = aie::load_v<pr>(A->scales + sm);
    aie::vector<bf16, pr> mins = aie::load_v<pr>(A->mins + sm);
    sm += M;
    aie::vector<bf16, pr * 8> cc[4];
#pragma clang loop unroll(full)
    for (int sv = 0; sv < 4; sv++) {
      aie::vector<uint4, pr * 8> q = aie::load_v<pr * 8>(qs_ptr);
      qs_ptr += pr * 4;
      aie::accum<accfloat, pr * 8> f;
      f.from_vector(aie::to_float(q, 0));
      cc[sv] = f.template to_vector<bf16>();
    }
    aie::accum<accfloat, pr> t[R];
#pragma clang loop unroll(full)
    for (int i = 0; i < R; i++)
      t[i] = aie::mul(cc[0].extract<pr>(0), b[i].get(0));
#pragma clang loop unroll(full)
    for (int sv = 0; sv < 4; sv++) {
#pragma clang loop unroll(full)
      for (int k = 0; k < 8; k++) {
        if (sv == 0 && k == 0)
          continue;
#pragma clang loop unroll(full)
        for (int i = 0; i < R; i++)
          t[i] = aie::mac(t[i], cc[sv].extract<pr>(k), b[i].get(sv * 8 + k));
      }
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < R; i++) {
      acc[i] = aie::mac(acc[i], t[i].template to_vector<bf16>(), scales);
      acc[i] = aie::mac(acc[i], mins, s[i][sub]);
    }
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < R; i++)
    aie::store_v(c[i] + row, acc[i].template to_vector<float>());
}

#ifdef MOE_SB
// The matrix unit's forms (AIE2P): a strip of a block (16 out-features) as bf16 weights, each 8
// in-features' codes decoded once to q scale + min (the group's) and split into two 8 x 8 tiles
// (strip_unit), which multiply 4-row tiles of x (moe_mx4_rows.cc's mx4_rows_mm), the products
// summed in float32. A core expands an expert's strip once and runs every row of the expert through
// it (moe_gu_deq / moe_gu_mm, moe_dn_deq / moe_dn_rows); rows of zeros add nothing.
constexpr int SB = MOE_SB;
static_assert(SB % 4 == 0, "rows in tiles of 4");
using MM = aie::mmul<4, 8, 8, bfloat16, bfloat16>;

static inline aie::vector<bf16, 128> rep8(aie::vector<bf16, 16> v) {
  aie::vector<bf16, 32> v2 = aie::concat(v, v);
  aie::vector<bf16, 64> v4 = aie::concat(v2, v2);
  return aie::concat(v4, v4);
}

#endif

// sums[g] = x[32 g] + ... + x[32 g + 31] for one k-block of x (q4nx's minimums).
inline void tile_sums(const bf16 *x, bf16 *sums) {
  for (int l = 0; l < KT / 32; l++)
    sums[l] = bf16(aie::reduce_add(aie::load_v<32>(x + 32 * l)));
}
#ifdef MOE_SB
#if defined(Q4KF)
// FastFlowLM's Q4_K unit (its decode overlay's q4k_to_npu order; flmdec's QuantizeQ4KUnit): strip h is
// rows 16 h + 2 r + par; a row's 8 in-features of unit j are 4 bytes [r][k] a par; w = q (S sc) + M mn
// with S sc and M mn a row's for the group g = j / 4. The codes are transposed to [k][r] first, so the
// row's factors repeat by 8 (a vector of 8 tiled), and the two pars zipped into [k][m] (m = 2 r + par).
static inline aie::vector<bf16, 64> tile8(aie::vector<bf16, 8> v) {
  const aie::vector<bf16, 16> v2 = aie::concat(v, v);
  const aie::vector<bf16, 32> v4 = aie::concat(v2, v2);
  return aie::concat(v4, v4);
}

// Strip h of a whole unit (its 32 units j of 8 in-features) into out[128 j ..] (strip_unit's tiles):
// a group's factors (S sc, M mn of its 8 rows a par) made once and tiled by 8, then its 4 units j.
static inline void q4kf_strip_all(const uint8_t *blk, int h, bf16 *out) {
  alignas(32) bf16 sa[2][64], ma[2][64];
#pragma clang loop unroll(full)
  for (int par = 0; par < 2; par++) {
    const int hp = 2 * h + par;
    const aie::vector<bf16, 64> S = tile8(aie::load_v<8>(reinterpret_cast<const bf16 *>(blk + 4608) + 8 * hp));
    const aie::vector<bf16, 64> M = tile8(aie::load_v<8>(reinterpret_cast<const bf16 *>(blk + 4672) + 8 * hp));
    aie::accum<accfloat, 64> sc, mn;
    sc.from_vector(aie::to_float(aie::load_v<64>(blk + 64 * hp), 0));
    mn.from_vector(aie::to_float(aie::load_v<64>(blk + 256 + 64 * hp), 0));
    aie::store_v(sa[par], aie::mul(sc.template to_vector<bf16>(), S).template to_vector<bf16>());
    aie::store_v(ma[par], aie::mul(mn.template to_vector<bf16>(), M).template to_vector<bf16>());
  }
  for (int g = 0; g < 8; g++) {
    const aie::vector<bf16, 64> sv0 = tile8(aie::load_v<8>(sa[0] + 8 * g)), sv1 = tile8(aie::load_v<8>(sa[1] + 8 * g));
    const aie::vector<bf16, 64> mv0 = tile8(aie::load_v<8>(ma[0] + 8 * g)), mv1 = tile8(aie::load_v<8>(ma[1] + 8 * g));
    const uint8_t *q0 = blk + 512 + 2048 * h + 32 * 4 * g, *q1 = q0 + 1024;
#pragma clang loop unroll(full)
    for (int jj = 0; jj < 4; jj++) {
      aie::accum<accfloat, 64> f0, f1, m0, m1;
      f0.from_vector(aie::to_float(aie::load_v<64>(reinterpret_cast<const uint4 *>(q0 + 32 * jj)), 0));
      f1.from_vector(aie::to_float(aie::load_v<64>(reinterpret_cast<const uint4 *>(q1 + 32 * jj)), 0));
      m0.from_vector(mv0);
      m1.from_vector(mv1);
      const aie::vector<bf16, 64> t0 = aie::mac(m0, aie::transpose(f0.template to_vector<bf16>(), 8, 8), sv0).template to_vector<bf16>();
      const aie::vector<bf16, 64> t1 = aie::mac(m1, aie::transpose(f1.template to_vector<bf16>(), 8, 8), sv1).template to_vector<bf16>();
      auto [lo, hi] = aie::interleave_zip(t0, t1, 1);
      auto [b0, b1] = aie::interleave_unzip(lo, hi, 8);
      bf16 *o = out + 128 * (4 * g + jj);
      aie::store_v(o, b0);
      aie::store_v(o + 64, b1);
    }
  }
}
#endif

// Unit j (8 in-features) of strip h of a block (q4nx, or kq's q2k / q3k) as weights rounded once to
// bf16, split into two [k 8][m 8] tiles for the matrix unit: out[0..63] out-features 0..7,
// out[64..127] 8..15.
static inline void strip_unit(const uint8_t *blk, int h, int j, bf16 *out) {
#if defined(Q4KF)
  (void)blk; (void)h; (void)j; (void)out; // Q4KF expands a whole strip at once (q4kf_strip_all)
#elif defined(KQ_BITS)
  const aie::vector<bf16, 128> w = kq::kq_weights(reinterpret_cast<const kq::kq_block *>(blk), h, j);
#else
  constexpr int pr = 16;
  const block_t *A = reinterpret_cast<const block_t *>(blk);
  const int sub = j / 4;
  const uint4 *qs_ptr = A->qs + h * (KT / 32) * 4 * (pr * 4) + j * (pr * 4);
  const uint32_t sm = h * pr + sub * MT;
  const aie::vector<bf16, 128> S = rep8(aie::load_v<pr>(A->scales + sm));
  const aie::vector<bf16, 128> Mn = rep8(aie::load_v<pr>(A->mins + sm));
  aie::vector<uint4, pr * 8> q = aie::load_v<pr * 8>(qs_ptr);
  aie::accum<accfloat, pr * 8> f;
  f.from_vector(aie::to_float(q, 0));
  aie::accum<accfloat, pr * 8> m;
  m.from_vector(Mn);
  const aie::vector<bf16, 128> w = aie::mac(m, f.template to_vector<bf16>(), S).template to_vector<bf16>();
#endif
#if !defined(Q4KF)
  auto [b0, b1] = aie::interleave_unzip(w.template extract<64>(0), w.template extract<64>(1), 8);
  aie::store_v(out, b0);
  aie::store_v(out + 64, b1);
#endif
}
#endif
} // namespace

extern "C" {

// The routing's row counts (each expert's, then the padding rows' at 256), 128 int32 an
// object of 256 bf16 (MoEGroupGateUp's x) or 256 of 512 (MoEGroupDown's), part of them.
void moe_rows_counts(const bf16 *a, int32_t *counts, int32_t part, int32_t words) {
  const int32_t *p = reinterpret_cast<const int32_t *>(a);
  for (int i = 0; i < words; i++)
    counts[part * words + i] = p[i];
}

// The gate and up of MoEGroupGateUp: a core's strip (16 out-features, ST) of each row.
constexpr int ST = 16;

void moe_gu_zero(float *g, float *u) {
  for (int i = 0; i < CAP * ST; i += 16) {
    aie::store_v(g + i, aie::zeros<float, 16>());
    aie::store_v(u + i, aie::zeros<float, 16>());
  }
}

// Row r of an expert: acc[r] += strip h of the block times one k-block x of the row.
void moe_gu_acc(const uint8_t *blk, const bf16 *x, float *acc, int32_t r, int32_t h) {
  alignas(32) bf16 sums[KT / 32];
  tile_sums(x, sums);
  const bf16 *xs[1] = {x}, *ss[1] = {sums};
  float *cs[1] = {acc + r * ST - h * ST};
  q4nx_strip<1>(reinterpret_cast<const block_t *>(blk), h, xs, cs, ss);
}

// Rows r and r + 1 at once (moe_gu_acc twice).
void moe_gu_acc2(const uint8_t *blk, const bf16 *x0, const bf16 *x1, float *acc, int32_t r,
                 int32_t h) {
  alignas(32) bf16 s0[KT / 32], s1[KT / 32];
  tile_sums(x0, s0);
  tile_sums(x1, s1);
  const bf16 *xs[2] = {x0, x1}, *ss[2] = {s0, s1};
  float *cs[2] = {acc + r * ST - h * ST, acc + (r + 1) * ST - h * ST};
  q4nx_strip<2>(reinterpret_cast<const block_t *>(blk), h, xs, cs, ss);
}


// y = silu(g[r]) u[r] (the strip's 16 out-features), then g[r] and u[r] back to zero.
void moe_gu_glu(float *g, float *u, int32_t r, bf16 *y) {
  float *gr = g + r * ST, *ur = u + r * ST;
  aie::vector<float, 16> gv = aie::load_v<16>(gr);
  aie::vector<float, 16> uv = aie::load_v<16>(ur);
  aie::store_v(gr, aie::mul(silu_vec<16>(gv), uv).template to_vector<float>());
  narrow_to_bf16<ST>(y, gr);
  aie::store_v(gr, aie::zeros<float, 16>());
  aie::store_v(ur, aie::zeros<float, 16>());
}

void moe_gu_pad(bf16 *y) {
  aie::store_v(y, aie::zeros<bf16, ST>());
}

// MoEGroupDown: a core's strip h (16 out-features) of a column block, both k-blocks (b0 for
// x[0..255], b1 for x[256..511]), for one row (moe_dn) or two (moe_dn2). The same sums and
// roundings as moe_rows_down's on those out-features.
void moe_dn(const uint8_t *b0, const uint8_t *b1, const bf16 *x, bf16 *y, int32_t h) {
  alignas(64) float acc[MT];
  alignas(32) bf16 sums[2 * KT / 32];
  aie::store_v(acc + h * ST, aie::zeros<float, 16>());
  tile_sums(x, sums);
  tile_sums(x + KT, sums + KT / 32);
  const bf16 *x0[1] = {x}, *x1[1] = {x + KT}, *s0[1] = {sums}, *s1[1] = {sums + KT / 32};
  float *c[1] = {acc};
#ifdef KQ_BITS
  aie::set_rounding(aie::rounding_mode::conv_even);
  (void)s0;
  (void)s1;
  kq::kq_strip<1>(reinterpret_cast<const kq::kq_block *>(b0), h, x0, c);
  kq::kq_strip<1>(reinterpret_cast<const kq::kq_block *>(b1), h, x1, c);
#else
  q4nx_strip<1>(reinterpret_cast<const block_t *>(b0), h, x0, c, s0);
  q4nx_strip<1>(reinterpret_cast<const block_t *>(b1), h, x1, c, s1);
#endif
  narrow_to_bf16<ST>(y, acc + h * ST);
}

void moe_dn2(const uint8_t *b0, const uint8_t *b1, const bf16 *xa, const bf16 *xb, bf16 *ya,
             bf16 *yb, int32_t h) {
  alignas(64) float a0[MT], a1[MT];
  alignas(32) bf16 sa[2 * KT / 32], sb[2 * KT / 32];
  aie::store_v(a0 + h * ST, aie::zeros<float, 16>());
  aie::store_v(a1 + h * ST, aie::zeros<float, 16>());
  tile_sums(xa, sa);
  tile_sums(xa + KT, sa + KT / 32);
  tile_sums(xb, sb);
  tile_sums(xb + KT, sb + KT / 32);
  const bf16 *x0[2] = {xa, xb}, *x1[2] = {xa + KT, xb + KT};
  const bf16 *s0[2] = {sa, sb}, *s1[2] = {sa + KT / 32, sb + KT / 32};
  float *c[2] = {a0, a1};
#ifdef KQ_BITS
  aie::set_rounding(aie::rounding_mode::conv_even);
  (void)s0;
  (void)s1;
  kq::kq_strip<2>(reinterpret_cast<const kq::kq_block *>(b0), h, x0, c);
  kq::kq_strip<2>(reinterpret_cast<const kq::kq_block *>(b1), h, x1, c);
#else
  q4nx_strip<2>(reinterpret_cast<const block_t *>(b0), h, x0, c, s0);
  q4nx_strip<2>(reinterpret_cast<const block_t *>(b1), h, x1, c, s1);
#endif
  narrow_to_bf16<ST>(ya, a0 + h * ST);
  narrow_to_bf16<ST>(yb, a1 + h * ST);
}

// A padding row's output: zeros.
void moe_rows_pad(bf16 *y) {
  aie::store_v(y, aie::zeros<bf16, MT>());
}

// y = the block's 32 out-features of one row x of the expert's activation (two
// k-blocks, b0 for x[0..255] and b1 for x[256..511]).
void moe_rows_down(const uint8_t *b0, const uint8_t *b1, const bf16 *x, bf16 *y) {
  alignas(64) float acc[MT];
  alignas(32) bf16 sums[2 * KT / 32];
  for (int i = 0; i < MT; i += 16)
    aie::store_v(acc + i, aie::zeros<float, 16>());
  tile_sums(x, sums);
  tile_sums(x + KT, sums + KT / 32);
  q4nx_accumulate<MT, KT>(reinterpret_cast<const block_t *>(b0), x, acc, sums);
  q4nx_accumulate<MT, KT>(reinterpret_cast<const block_t *>(b1), x + KT, acc, sums + KT / 32);
  narrow_to_bf16<MT>(y, acc);
}

// moe_rows_down for two rows at once.
void moe_rows_down2(const uint8_t *b0, const uint8_t *b1, const bf16 *x0, const bf16 *x1,
                    bf16 *y0, bf16 *y1) {
  alignas(64) float a0[MT], a1[MT];
  alignas(32) bf16 s0[2 * KT / 32], s1[2 * KT / 32];
  for (int i = 0; i < MT; i += 16) {
    aie::store_v(a0 + i, aie::zeros<float, 16>());
    aie::store_v(a1 + i, aie::zeros<float, 16>());
  }
  tile_sums(x0, s0);
  tile_sums(x0 + KT, s0 + KT / 32);
  tile_sums(x1, s1);
  tile_sums(x1 + KT, s1 + KT / 32);
  q4nx_accumulate2<MT, KT>(reinterpret_cast<const block_t *>(b0), x0, x1, a0, a1, s0, s1);
  q4nx_accumulate2<MT, KT>(reinterpret_cast<const block_t *>(b1), x0 + KT, x1 + KT, a0, a1,
                           s0 + KT / 32, s1 + KT / 32);
  narrow_to_bf16<MT>(y0, a0);
  narrow_to_bf16<MT>(y1, a1);
}

#ifdef MOE_SB
// MoEGroupDown on the matrix unit: strip h (16 out-features) of an expert's column block, both
// k-blocks (b0 for a[0..255], b1 for a[256..511]), as bf16 weights once an expert: wd is
// [unit 64][tile 2][k 8][m 8] (strip_unit's).
void moe_dn_deq(const uint8_t *b0, const uint8_t *b1, bf16 *wd, int32_t h) {
  aie::set_rounding(aie::rounding_mode::conv_even);
#if defined(Q4KF)
  q4kf_strip_all(b0, h, wd);
  q4kf_strip_all(b1, h, wd + 128 * (KT / 8));
#else
  for (int j = 0; j < KT / 8; j++)
    strip_unit(b0, h, j, wd + 128 * j);
  for (int j = 0; j < KT / 8; j++)
    strip_unit(b1, h, j, wd + 128 * (KT / 8 + j));
#endif
}

// Four rows of the expert's activation (a row 2 KT) times wd: y_r = the strip's 16 out-features
// of row r, float32 sums over the 512 in-features rounded once to bf16. A shorter tile passes the
// same row (and its y) more than once.
void moe_dn_rows(const bf16 *wd, const bf16 *x0, const bf16 *x1, const bf16 *x2, const bf16 *x3,
                 bf16 *y0, bf16 *y1, bf16 *y2, bf16 *y3) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  MM c0 = MM(), c1 = MM();
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(2 * KT / 8)
  for (int j = 0; j < 2 * KT / 8; j++) {
    aie::vector<bf16, 32> a = aie::concat(aie::load_v<8>(x0 + 8 * j), aie::load_v<8>(x1 + 8 * j),
                                          aie::load_v<8>(x2 + 8 * j), aie::load_v<8>(x3 + 8 * j));
    c0.mac(a, aie::load_v<64>(wd + 128 * j));
    c1.mac(a, aie::load_v<64>(wd + 128 * j + 64));
  }
  const aie::vector<float, 32> v0 = c0.template to_vector<float>();
  const aie::vector<float, 32> v1 = c1.template to_vector<float>();
  bf16 *ys[4] = {y0, y1, y2, y3};
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; r++) {
    aie::accum<accfloat, 16> acc;
    acc.from_vector(aie::concat(v0.template extract<8>(r), v1.template extract<8>(r)));
    aie::store_v(ys[r], acc.template to_vector<bf16>());
  }
}
#endif

#ifdef MOE_SB
// MoEGroupGateUpTiles: strip h of a block as bf16 weights (wd: [unit 32][tile 2][k 8][m 8],
// strip_unit's), once an expert and k-block, for every tile of the expert's rows.
void moe_gu_deq(const uint8_t *blk, bf16 *wd, int32_t h) {
  aie::set_rounding(aie::rounding_mode::conv_even);
#if defined(Q4KF)
  q4kf_strip_all(blk, h, wd);
#else
  for (int j = 0; j < KT / 8; j++)
    strip_unit(blk, h, j, wd + 128 * j);
#endif
}

#if defined(Q4KF)
// moe_gu_deq of a block's gate and up units side by side (FastFlowLM's Q4_K, bonsaiai's layout).
void moe_gu_deq2(const uint8_t *pair, bf16 *wg, bf16 *wu, int32_t h) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  q4kf_strip_all(pair, h, wg);
  q4kf_strip_all(pair + 4736, h, wu);
}
#endif

// Rows r .. r + MOE_SB - 1 (an object of x, rows KT apart, an expert's rows padded with zeros):
// acc[r..] += wd times them, the products summed in float32 over the block.
void moe_gu_mm(const bf16 *wd, const bf16 *x, float *acc, int32_t r) {
  constexpr int G = SB / 4;
  aie::set_rounding(aie::rounding_mode::conv_even);
  MM c[G][2];
#pragma clang loop unroll(full)
  for (int g = 0; g < G; g++) {
    c[g][0] = MM();
    c[g][1] = MM();
  }
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(KT / 8)
  for (int j = 0; j < KT / 8; j++) {
    const aie::vector<bf16, 64> b0 = aie::load_v<64>(wd + 128 * j);
    const aie::vector<bf16, 64> b1 = aie::load_v<64>(wd + 128 * j + 64);
#pragma clang loop unroll(full)
    for (int g = 0; g < G; g++) {
      const bf16 *xr = x + (4 * g) * KT + 8 * j;
      aie::vector<bf16, 32> a = aie::concat(aie::load_v<8>(xr), aie::load_v<8>(xr + KT),
                                            aie::load_v<8>(xr + 2 * KT), aie::load_v<8>(xr + 3 * KT));
      c[g][0].mac(a, b0);
      c[g][1].mac(a, b1);
    }
  }
  float *base = acc + r * ST;
#pragma clang loop unroll(full)
  for (int g = 0; g < G; g++) {
#pragma clang loop unroll(full)
    for (int t = 0; t < 2; t++) {
      aie::vector<float, 32> v = c[g][t].template to_vector<float>();
#pragma clang loop unroll(full)
      for (int q = 0; q < 4; q++) {
        float *dst = base + (4 * g + q) * 16 + 8 * t;
        aie::store_v(dst, aie::add(aie::load_v<8>(dst), v.template extract<8>(q)));
      }
    }
  }
}
#endif

} // extern "C"
