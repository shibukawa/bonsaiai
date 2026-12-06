//===- dense_layer.cc - Dense decoder single-row decode step ----*- C++ -*-===//
//
// Parameterized single-row decode step on one 8-column x 4-row AIE2 array for
// dense RMSNorm + GQA/RoPE + SwiGLU decoder models (Qwen3, Qwen2, PLaMo 3).
// Reads standard iron_q4 (32, 256) blocks directly (q4, q6, q8) with no
// duplicate weights.
//
// Phases (4-bit kind codes packed into RTP words):
//   K_QKV  (1): [optional SandwichAdd] + RMSNorm + Q/K/V proj (+ bias) -> y_qkv, y_r1
//   K_ATT  (2): [active KV cols] optional Q/K RMSNorm + RoPE + KV write + GQA -> KV, y_att
//   K_OUT  (3): o_proj -> y_mix
//   K_GATE (4): [optional SandwichAdd] + RMSNorm + gate_proj -> y_gate, y_r2
//   K_UP   (5): up_proj * SiLU(y_gate) -> y_act (reuses st->x / st->sums from K_GATE)
//   K_DOWN (6): down_proj -> y_out
//   K_H    (7): [optional SandwichAdd] + final RMSNorm + lm_head -> yh
//===----------------------------------------------------------------------===//

#include "q4nx.h"
#include "utils.h"

#include "common/f32_split.h"
#include "common/scalar_f32.h"

#include <stdint.h>

#ifndef D_H
#define D_H 2048
#endif
#ifndef D_INTER
#define D_INTER 6144
#endif
#ifndef D_AH
#define D_AH 16
#endif
#ifndef D_G
#define D_G 8
#endif
#ifndef D_D
#define D_D 128
#endif
#ifndef D_WIN
#define D_WIN 0
#endif
#ifndef D_EPS
#define D_EPS 1e-6f
#endif
#ifndef D_ATTN_FMT
#define D_ATTN_FMT 8
#endif
#ifndef D_MLP_FMT
#define D_MLP_FMT 8
#endif
#ifndef D_HEAD_FMT
#define D_HEAD_FMT 8
#endif
#ifndef D_BLOCK_BYTES
#define D_BLOCK_BYTES 8704
#endif
#ifndef D_HEAD_NORMS
#define D_HEAD_NORMS 1
#endif
#ifndef D_QKV_BIAS
#define D_QKV_BIAS 0
#endif
#ifndef D_SANDWICH
#define D_SANDWICH 0
#endif
#ifndef D_HOUTS
#define D_HOUTS 297
#endif
#ifndef D_CUT
#define D_CUT 0
#endif
#ifndef D_MAX_SEQ
#define D_MAX_SEQ 2048
#endif
#ifndef D_TAG
#define D_TAG base
#endif
#ifndef D_ATT
#define D_ATT 1
#endif

#define D_CAT2(a, b) a##_##b
#define D_CAT(a, b) D_CAT2(a, b)
#define D_SYM(name) D_CAT(D_TAG, name)

#define D_COLD __attribute__((minsize))
#define D_COLD_FN __attribute__((noinline, minsize))

constexpr int DL_COLS = 8;
constexpr int DL_CORES = 4;
constexpr int DL_H = D_H;
constexpr int DL_INTER = D_INTER;
constexpr int DL_AH = D_AH;
constexpr int DL_G = D_G;
constexpr int DL_D = D_D;
constexpr int DL_Q_PER_KV = DL_AH / DL_G;
constexpr int DL_COLS_PER_KV = DL_COLS / DL_G;
constexpr int DL_MT = 32;
constexpr int DL_PR = 16;
constexpr int DL_KT = 256;
constexpr int DL_H_PAD = ((DL_H + DL_KT - 1) / DL_KT) * DL_KT;
constexpr int DL_ATT_IN = DL_AH * DL_D;
constexpr int DL_ATT_IN_PAD = ((DL_ATT_IN + DL_KT - 1) / DL_KT) * DL_KT;
constexpr int DL_INTER_PAD = ((DL_INTER + DL_KT - 1) / DL_KT) * DL_KT;
constexpr int DL_XO = 4096;
constexpr int DL_X_CAP0 = (DL_ATT_IN_PAD > DL_H_PAD ? DL_ATT_IN_PAD : DL_H_PAD);
constexpr int DL_X_CAP = (DL_XO > DL_X_CAP0 ? DL_XO : DL_X_CAP0);
constexpr int DL_TOK = 32;
constexpr int DL_MAX_KV_CHUNKS = (D_MAX_SEQ + DL_TOK - 1) / DL_TOK;
constexpr int DL_CB_Q = (DL_AH * DL_D) / 64 / DL_COLS;
constexpr int DL_CB_KV = (DL_G * DL_D) / 64 / DL_COLS;
constexpr int DL_CB_QKV = DL_CB_Q + 2 * DL_CB_KV;
constexpr int DL_CB_INTER = DL_INTER / 64 / DL_COLS;
constexpr int DL_CB_H = DL_H / 64 / DL_COLS;
constexpr int DL_Q_CHUNKS = (DL_Q_PER_KV == 2) ? 1 : ((DL_Q_PER_KV + 3) / 4);
constexpr int DL_ATT_EMITS = (DL_Q_PER_KV == 2) ? 4 : (8 * DL_Q_CHUNKS);
constexpr int DL_NEED_SUMS = (D_ATTN_FMT == 4 || D_MLP_FMT == 4 || D_HEAD_FMT == 4) ? 1 : 0;
constexpr int DL_QKV_BIAS_CHUNKS = D_QKV_BIAS ? ((DL_ATT_IN + 2 * DL_G * DL_D + DL_XO - 1) / DL_XO) : 0;

enum {
  K_QKV = 1,
  K_ATT = 2,
  K_OUT = 3,
  K_GLU = 4,
  K_DOWN = 6,
  K_H = 7,
  K_DOWN_PART0 = 8,
  K_DOWN_PART = 9,
};

struct dl_dn_plan_t {
  int count;
  int k[8];
};

constexpr dl_dn_plan_t dl_make_dn_plan() {
  dl_dn_plan_t p{};
  const int bounds[2] = {D_CUT > 0 ? D_CUT : DL_INTER, DL_INTER};
  const int n_segs = (D_CUT > 0) ? 2 : 1;
  int prev = 0;
  for (int s = 0; s < n_segs; s++) {
    int rem = bounds[s] - prev;
    while (rem > 0) {
      int take = (rem > DL_XO) ? DL_XO : rem;
      p.k[p.count++] = take;
      rem -= take;
    }
    prev = bounds[s];
  }
  return p;
}
constexpr dl_dn_plan_t DL_DN_PLAN = dl_make_dn_plan();

using q4_blk_t = q4nx_block<DL_MT, DL_KT>;

struct q6_blk_t {
  bf16 scales[DL_MT * DL_KT / 32];
  uint8_t lo[DL_MT * DL_KT / 2];
  uint8_t hi[DL_MT * DL_KT / 4];
};
static_assert(sizeof(q6_blk_t) == 6656, "q6 block bytes");

struct q8_blk_t {
  bf16 scales[DL_MT * DL_KT / 32];
  int8_t qs[DL_MT * DL_KT];
};
static_assert(sizeof(q8_blk_t) == 8704, "q8 block bytes");

struct dense_state {
  alignas(64) float acc[DL_MT];
  alignas(64) bf16 x[DL_X_CAP];
  alignas(64) bf16 res[DL_CB_H * 16];
  alignas(64) bf16 sums[DL_NEED_SUMS ? (DL_X_CAP / 32) : 32];
#if D_QKV_BIAS
  alignas(64) bf16 qkv_bias[DL_CB_QKV * DL_PR];
#endif
  union {
    alignas(64) bf16 glu_out[16];
    alignas(64) float acc_dn[DL_CB_H][DL_MT];
#if D_ATT
    struct {
      alignas(64) bf16 q[DL_Q_CHUNKS][DL_D];
      alignas(64) bf16 kcur[DL_D];
      alignas(64) bf16 vcur[DL_D];
      alignas(64) float o[DL_Q_CHUNKS][DL_D];
      alignas(64) bf16 s_hist[DL_Q_CHUNKS][DL_MAX_KV_CHUNKS][DL_TOK];
      float m[DL_Q_CHUNKS];
      float l[DL_Q_CHUNKS];
    } att;
#endif
  };
};

namespace {

#if D_ATTN_FMT == 4 || D_MLP_FMT == 4 || D_HEAD_FMT == 4
__attribute__((noinline)) void dl_acc_q4(const q4_blk_t *A, const bf16 *B, const bf16 *sums, float *c) {
  q4nx_accumulate<DL_MT, DL_KT>(A, B, c, sums);
}
#endif

#if D_ATTN_FMT == 6 || D_MLP_FMT == 6 || D_HEAD_FMT == 6
static inline aie::vector<int8_t, 8 * DL_PR> dl_q6_codes(const q6_blk_t *A, int u) {
  aie::vector<uint4, 8 * DL_PR> l4 =
      aie::load_v<8 * DL_PR>(reinterpret_cast<const uint4 *>(A->lo + u * 4 * DL_PR));
  aie::vector<uint8_t, 8 * DL_PR> lo = aie::unpack(l4);
  aie::vector<uint8_t, 2 * DL_PR> hb = aie::load_v<2 * DL_PR>(A->hi + u * 2 * DL_PR);
  aie::vector<uint8_t, 2 * DL_PR> h0 = aie::bit_and(uint8_t(3), hb);
  aie::vector<uint8_t, 2 * DL_PR> h1 = aie::bit_and(uint8_t(3), aie::downshift(hb, 2));
  aie::vector<uint8_t, 2 * DL_PR> h2 = aie::bit_and(uint8_t(3), aie::downshift(hb, 4));
  aie::vector<uint8_t, 2 * DL_PR> h3 = aie::downshift(hb, 6);
  aie::vector<uint8_t, 8 * DL_PR> hi = aie::concat(h0, h1, h2, h3);
  aie::vector<uint8_t, 8 * DL_PR> u8 = aie::bit_or(lo, aie::upshift(hi, 4));
  return aie::sub(aie::vector_cast<int8_t>(u8), int8_t(32));
}

__attribute__((noinline)) void dl_acc_q6(const q6_blk_t *A, const bf16 *B, float *c) {
  int u = 0;
  AIE_LOOP_RANGE(DL_MT / DL_PR, DL_MT / DL_PR)
  for (int row = 0; row < DL_MT; row += DL_PR) {
    aie::accum<accfloat, DL_PR> c_accum;
    c_accum.from_vector(aie::load_v<DL_PR>(c + row));
    const bf16 *it_B = B;
    uint32_t scale_offset = row;
    AIE_LOOP_RANGE(DL_KT / 32, DL_KT / 32)
    for (int sub = 0; sub < DL_KT / 32; sub++) {
      aie::vector<bf16, 32> b_col = aie::load_v<32>(it_B);
      it_B += 32;
      aie::vector<bf16, DL_PR> a_scales = aie::load_v<DL_PR>(A->scales + scale_offset);
      scale_offset += DL_MT;
      aie::vector<bf16, DL_PR * 8> a_bf16[4];
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
        aie::vector<int8_t, DL_PR * 8> a = dl_q6_codes(A, u + sv);
        aie::accum<accfloat, DL_PR * 8> acc;
        acc.from_vector(aie::to_float(a, 0));
        a_bf16[sv] = acc.template to_vector<bf16>();
      }
      u += 4;
      aie::accum<accfloat, DL_PR> t = aie::mul(a_bf16[0].extract<DL_PR>(0), b_col.get(0));
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
#pragma clang loop unroll(full)
        for (int cc = 0; cc < 8; cc++) {
          if (sv == 0 && cc == 0)
            continue;
          t = aie::mac(t, a_bf16[sv].extract<DL_PR>(cc), b_col.get(sv * 8 + cc));
        }
      }
      aie::vector<bf16, DL_PR> hi = t.template to_vector<bf16>();
      aie::vector<bf16, DL_PR> lo = aie::mac(t, hi, bf16(-1.0f)).template to_vector<bf16>();
      c_accum = aie::mac(c_accum, hi, a_scales);
      c_accum = aie::mac(c_accum, lo, a_scales);
    }
    aie::store_v(c + row, c_accum.template to_vector<float>());
  }
}
#endif

#if D_ATTN_FMT == 8 || D_MLP_FMT == 8 || D_HEAD_FMT == 8
__attribute__((noinline)) void dl_acc_q8(const q8_blk_t *A, const bf16 *B, float *c) {
  const int8_t *qs_ptr = A->qs;
  AIE_LOOP_RANGE(DL_MT / DL_PR, DL_MT / DL_PR)
  for (int row = 0; row < DL_MT; row += DL_PR) {
    aie::accum<accfloat, DL_PR> c_accum;
    c_accum.from_vector(aie::load_v<DL_PR>(c + row));
    const bf16 *it_B = B;
    uint32_t scale_offset = row;
    AIE_LOOP_RANGE(DL_KT / 32, DL_KT / 32)
    for (int sub = 0; sub < DL_KT / 32; sub++) {
      aie::vector<bf16, 32> b_col = aie::load_v<32>(it_B);
      it_B += 32;
      aie::vector<bf16, DL_PR> a_scales = aie::load_v<DL_PR>(A->scales + scale_offset);
      scale_offset += DL_MT;
      aie::vector<bf16, DL_PR * 8> a_bf16[4];
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
        aie::vector<int8_t, DL_PR * 8> a = aie::load_v<DL_PR * 8>(qs_ptr);
        qs_ptr += DL_PR * 8;
        aie::accum<accfloat, DL_PR * 8> acc;
        acc.from_vector(aie::to_float(a, 0));
        a_bf16[sv] = acc.template to_vector<bf16>();
      }
      aie::accum<accfloat, DL_PR> t = aie::mul(a_bf16[0].extract<DL_PR>(0), b_col.get(0));
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
#pragma clang loop unroll(full)
        for (int cc = 0; cc < 8; cc++) {
          if (sv == 0 && cc == 0)
            continue;
          t = aie::mac(t, a_bf16[sv].extract<DL_PR>(cc), b_col.get(sv * 8 + cc));
        }
      }
      aie::vector<bf16, DL_PR> hi = t.template to_vector<bf16>();
      aie::vector<bf16, DL_PR> lo = aie::mac(t, hi, bf16(-1.0f)).template to_vector<bf16>();
      c_accum = aie::mac(c_accum, hi, a_scales);
      c_accum = aie::mac(c_accum, lo, a_scales);
    }
    aie::store_v(c + row, c_accum.template to_vector<float>());
  }
}
#endif

static inline void dl_acc_fmt(int fmt, const uint8_t *blk, const bf16 *B, const bf16 *sums, float *c) {
#if D_ATTN_FMT == 4 || D_MLP_FMT == 4 || D_HEAD_FMT == 4
  if (fmt == 4) {
    dl_acc_q4(reinterpret_cast<const q4_blk_t *>(blk), B, sums, c);
    return;
  }
#endif
#if D_ATTN_FMT == 6 || D_MLP_FMT == 6 || D_HEAD_FMT == 6
  if (fmt == 6) {
    dl_acc_q6(reinterpret_cast<const q6_blk_t *>(blk), B, c);
    return;
  }
#endif
#if D_ATTN_FMT == 8 || D_MLP_FMT == 8 || D_HEAD_FMT == 8
  if (fmt == 8) {
    dl_acc_q8(reinterpret_cast<const q8_blk_t *>(blk), B, c);
    return;
  }
#endif
}

template <int N> D_COLD_FN void dl_zero(float *p) {
  const aie::vector<float, 16> z = aie::zeros<float, 16>();
  for (int i = 0; i < N; i += 16)
    aie::store_v(p + i, z);
}

D_COLD_FN void dl_zero_bf16(bf16 *p, int n) {
  const aie::vector<bf16, 32> z = aie::zeros<bf16, 32>();
  for (int i = 0; i < n; i += 32)
    aie::store_v(p + i, z);
}

static inline float dl_scalar_fma(float a, float b, float c) {
  aie::accum<accfloat, 16> acc;
  acc.from_vector(aie::broadcast<float, 16>(c));
  return aie::mac(acc, aie::broadcast<float, 16>(a), b).to_vector<float>()[0];
}

static inline float dl_inv_rms_h(const bf16 *v) {
  aie::accum<accfloat, 32> sq = aie::zeros<accfloat, 32>();
  for (int i = 0; i < DL_H; i += 32) {
    const aie::vector<bf16, 32> x = aie::load_v<32>(v + i);
    sq = aie::mac_square(sq, x);
  }
  const float ms = aie::reduce_add(sq.template to_vector<float>());
  return scalar_invsqrt(dl_scalar_fma(ms, 1.0f / DL_H, D_EPS));
}

D_COLD_FN void dl_scale_row(const bf16 *src, const bf16 *w, const bf16 *add, bf16 *dst, float s) {
  const Limbs<32> sl = bf16_limbs(aie::accum<accfloat, 32>(aie::broadcast<float, 32>(s)));
  const aie::vector<bf16, 32> one = aie::broadcast<bf16, 32>(1.0f);
#pragma clang loop unroll(disable)
  for (int i = 0; i < DL_H; i += 32) {
    aie::vector<bf16, 32> p =
        mul_limbs(bf16_limbs(mul_limbs(sl, aie::load_v<32>(src + i))), aie::load_v<32>(w + i))
            .template to_vector<bf16>();
    if (add != nullptr)
      p = aie::mac(aie::mul(p, one), aie::load_v<32>(add + i), one).template to_vector<bf16>();
    aie::store_v(dst + i, p);
  }
}

alignas(64) static const float DL_EXP_C[16] = {
    1.4426950408889634f, 0.6931471805599453f, -87.3f, 88.7f,
    1.0f, 0.5f, 0.16666666666666666f, 0.041666666666666664f,
    0.008333333333333333f, 0.001388888888888889f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f,
};

static inline aie::vector<float, 32> dl_exp32(aie::vector<float, 32> d) {
  const aie::vector<float, 32> lo = aie::broadcast<float, 32>(DL_EXP_C[2]);
  const aie::vector<float, 32> hi = aie::broadcast<float, 32>(DL_EXP_C[3]);
  d = aie::max(lo, aie::min(hi, d));
  const aie::vector<float, 32> ln2 = aie::broadcast<float, 32>(DL_EXP_C[1]);
  const aie::vector<float, 32> log2e = aie::broadcast<float, 32>(DL_EXP_C[0]);
  const aie::vector<float, 32> n_f =
      aie::to_float(aie::to_fixed<int32_t>(aie::mul(d, log2e).template to_vector<float>(), 0), 0);
  const aie::vector<float, 32> r =
      aie::msc(aie::accum<accfloat, 32>(d), n_f, ln2).template to_vector<float>();
  aie::vector<float, 32> p = aie::broadcast<float, 32>(DL_EXP_C[9]);
  p = aie::mac(aie::accum<accfloat, 32>(aie::broadcast<float, 32>(DL_EXP_C[8])), p, r).template to_vector<float>();
  p = aie::mac(aie::accum<accfloat, 32>(aie::broadcast<float, 32>(DL_EXP_C[7])), p, r).template to_vector<float>();
  p = aie::mac(aie::accum<accfloat, 32>(aie::broadcast<float, 32>(DL_EXP_C[6])), p, r).template to_vector<float>();
  p = aie::mac(aie::accum<accfloat, 32>(aie::broadcast<float, 32>(DL_EXP_C[5])), p, r).template to_vector<float>();
  p = aie::mac(aie::accum<accfloat, 32>(aie::broadcast<float, 32>(DL_EXP_C[4])), p, r).template to_vector<float>();
  p = aie::mac(aie::accum<accfloat, 32>(aie::broadcast<float, 32>(DL_EXP_C[4])), p, r).template to_vector<float>();
  const aie::vector<int32_t, 32> n_i = aie::to_fixed<int32_t>(n_f, 0);
  const aie::vector<int32_t, 32> scale_i = aie::upshift(aie::add(n_i, int32_t(127)), 23);
  return aie::mul(p, scale_i.template cast_to<float>()).template to_vector<float>();
}

static inline aie::vector<float, 16> dl_exp16(aie::vector<float, 16> d) {
  return dl_exp32(aie::concat(d, d)).template extract<16>(0);
}

D_COLD_FN void dl_sums(const bf16 *x, bf16 *sums, int n) {
  if (!DL_NEED_SUMS)
    return;
  for (int l = 0; l < n / 32; l++)
    sums[l] = bf16(aie::reduce_add(aie::load_v<32>(x + 32 * l)));
}

#if D_ATT
alignas(64) static const float DL_IDX32[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
};

D_COLD_FN void dl_rope_head(const bf16 *src, const bf16 *nw, const bf16 *ang, bf16 *dst) {
  alignas(64) bf16 nrm[DL_D];
#if D_HEAD_NORMS
  constexpr int L = 64;
  aie::accum<accfloat, L> acc = aie::zeros<accfloat, L>();
  aie::vector<bf16, L> xv[2];
#pragma clang loop unroll(disable)
  for (int i = 0; i < 2; i++) {
    xv[i] = aie::load_v<L>(src + i * L);
    acc = aie::mac_square(acc, xv[i]);
  }
  const float sum_sq = aie::reduce_add(acc.template to_vector<float>());
  const float inv_rms = scalar_invsqrt(dl_scalar_fma(sum_sq, 1.0f / DL_D, D_EPS));
  aie::accum<accfloat, L> a;
  a.from_vector(aie::broadcast<float, L>(inv_rms));
  const aie::vector<bf16, L> s_hi = a.template to_vector<bf16>();
  const aie::vector<bf16, L> s_lo =
      aie::msc(a, s_hi, aie::broadcast<bf16, L>(1.0f)).template to_vector<bf16>();
#pragma clang loop unroll(disable)
  for (int i = 0; i < 2; i++) {
    aie::vector<bf16, L> u = aie::mac(aie::mul(xv[i], s_lo), xv[i], s_hi).template to_vector<bf16>();
    aie::store_v(nrm + i * L, aie::mul(u, aie::load_v<L>(nw + i * L)).template to_vector<bf16>());
  }
#else
  (void)nw;
  for (int i = 0; i < DL_D; i += 32)
    aie::store_v(nrm + i, aie::load_v<32>(src + i));
#endif
#pragma clang loop unroll(disable)
  for (int i = 0; i < 64; i += 32) {
    auto cs = aie::interleave_unzip(aie::load_v<32>(ang + 2 * i), aie::load_v<32>(ang + 2 * i + 32), 1);
    const aie::vector<bf16, 32> co = cs.first;
    const aie::vector<bf16, 32> si = cs.second;
    const aie::vector<bf16, 32> x1 = aie::load_v<32>(nrm + i);
    const aie::vector<bf16, 32> x2 = aie::load_v<32>(nrm + 64 + i);
    const aie::accum<accfloat, 32> c = aie::msc(aie::mul(x1, co), x2, si);
    const aie::accum<accfloat, 32> d = aie::mac(aie::mul(x1, si), x2, co);
    aie::store_v(dst + i, c.template to_vector<bf16>());
    aie::store_v(dst + 64 + i, d.template to_vector<bf16>());
  }
}

D_COLD_FN void dl_attend_begin(const bf16 *x, dense_state *st, const int32_t *cnt) {
  const int core = cnt[7];
  const bf16 *qg = x;
  const bf16 *kcur = qg + DL_Q_PER_KV * DL_D;
  const bf16 *vcur = kcur + DL_D;
  const bf16 *wqn = vcur + DL_D;
  const bf16 *wkn = wqn + (D_HEAD_NORMS ? DL_D : 0);
  const bf16 *ang = wkn + (D_HEAD_NORMS ? DL_D : 0);

  dl_rope_head(kcur, wkn, ang, st->att.kcur);
  for (int i = 0; i < DL_D; i += 32)
    aie::store_v(st->att.vcur + i, aie::load_v<32>(vcur + i));

  constexpr float SCALE = 0.0883883476f; // 1 / sqrt(128)
  for (int ch = 0; ch < DL_Q_CHUNKS; ch++) {
    const int h = (DL_Q_PER_KV == 2) ? (core / 2) : (ch * 4 + core);
    if (h < DL_Q_PER_KV) {
      dl_rope_head(qg + h * DL_D, wqn, ang, st->att.q[ch]);
      aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
      for (int i = 0; i < DL_D; i += 32)
        acc = aie::mac(acc, aie::load_v<32>(st->att.q[ch] + i), aie::load_v<32>(st->att.kcur + i));
      const float score0 = dl_scalar_fma(aie::reduce_add(acc.template to_vector<float>()), SCALE, 0.0f);
      st->att.m[ch] = score0;
      st->att.l[ch] = score0; // holds score0 until V pass b==0
    }
  }
}

D_COLD_FN void dl_attend_k_block(const bf16 *k_blk, dense_state *st, const int32_t *cnt, int ch_idx, int left) {
  if (left <= 0)
    return;
  if (left > DL_TOK)
    left = DL_TOK;
  const int core = cnt[7];
  constexpr float SCALE = 0.0883883476f;

  for (int ch = 0; ch < DL_Q_CHUNKS; ch++) {
    const int h = (DL_Q_PER_KV == 2) ? (core / 2) : (ch * 4 + core);
    if (h >= DL_Q_PER_KV)
      continue;

    const aie::vector<bf16, 32> q0 = aie::load_v<32>(st->att.q[ch] + 0);
    const aie::vector<bf16, 32> q1 = aie::load_v<32>(st->att.q[ch] + 32);
    const aie::vector<bf16, 32> q2 = aie::load_v<32>(st->att.q[ch] + 64);
    const aie::vector<bf16, 32> q3 = aie::load_v<32>(st->att.q[ch] + 96);

    alignas(64) float s[32];
    const bf16 *kp = k_blk;
#pragma clang loop unroll(disable)
    for (int t = 0; t < DL_TOK; t++) {
      aie::accum<accfloat, 32> acc = aie::mul(q0, aie::load_v<32>(kp));
      acc = aie::mac(acc, q1, aie::load_v<32>(kp + 32));
      acc = aie::mac(acc, q2, aie::load_v<32>(kp + 64));
      acc = aie::mac(acc, q3, aie::load_v<32>(kp + 96));
      s[t] = aie::reduce_add(acc.template to_vector<float>());
      kp += DL_D;
    }

    aie::vector<float, 32> sv = aie::mul(aie::load_v<32>(s), SCALE).template to_vector<float>();
    const auto valid = aie::lt(aie::load_v<32>(DL_IDX32), aie::broadcast<float, 32>((float)left));
    sv = aie::select(aie::broadcast<float, 32>(-1.0e30f), sv, valid);
    const float bmax = aie::reduce_max(sv);
    if (bmax > st->att.m[ch])
      st->att.m[ch] = bmax;
    aie::accum<accfloat, 32> sa;
    sa.from_vector(sv);
    aie::store_v(st->att.s_hist[ch][ch_idx], sa.template to_vector<bf16>());
  }
}

D_COLD_FN void dl_attend_v_block(const bf16 *v_blk, dense_state *st, const int32_t *cnt, int ch_idx, int left) {
  if (left > DL_TOK)
    left = DL_TOK;
  const int core = cnt[7];
  for (int ch = 0; ch < DL_Q_CHUNKS; ch++) {
    const int h = (DL_Q_PER_KV == 2) ? (core / 2) : (ch * 4 + core);
    if (h >= DL_Q_PER_KV)
      continue;
    if (ch_idx == 0) {
      const float w0 = dl_exp16(aie::broadcast<float, 16>(st->att.l[ch] - st->att.m[ch])).get(0);
      st->att.l[ch] = w0;
      const aie::vector<bf16, 32> w0v = aie::broadcast<bf16, 32>(bf16(w0));
      for (int i = 0; i < DL_D; i += 32) {
        aie::accum<accfloat, 32> vf = aie::mul(aie::load_v<32>(st->att.vcur + i), w0v);
        aie::store_v(st->att.o[ch] + i, vf.template to_vector<float>());
      }
    }
    if (left <= 0)
      continue;

    aie::accum<accfloat, 32> sa;
    sa.from_vector(aie::load_v<32>(st->att.s_hist[ch][ch_idx]));
    const aie::vector<float, 32> sv = sa.template to_vector<float>();
    const auto valid = aie::lt(aie::load_v<32>(DL_IDX32), aie::broadcast<float, 32>((float)left));
    const aie::vector<float, 32> p = dl_exp32(aie::sub(sv, aie::broadcast<float, 32>(st->att.m[ch])));
    const aie::vector<float, 32> p_masked = aie::select(aie::zeros<float, 32>(), p, valid);
    st->att.l[ch] += aie::reduce_add(p_masked);

    alignas(64) bf16 p_bf16[DL_TOK];
    {
      aie::accum<accfloat, 32> pa;
      pa.from_vector(p_masked);
      aie::store_v(p_bf16, pa.template to_vector<bf16>());
    }

    for (int d0 = 0; d0 < DL_D; d0 += 32) {
      aie::accum<accfloat, 32> vacc;
      vacc.from_vector(aie::load_v<32>(st->att.o[ch] + d0));
      const bf16 *vp = v_blk + d0;
#pragma clang loop unroll(disable)
      for (int t = 0; t < left; t++) {
        const aie::vector<bf16, 32> pt = aie::broadcast<bf16, 32>(p_bf16[t]);
        vacc = aie::mac(vacc, pt, aie::load_v<32>(vp));
        vp += DL_D;
      }
      aie::store_v(st->att.o[ch] + d0, vacc.template to_vector<float>());
    }
  }
}
#endif

} // namespace

extern "C" {

// cnt[0]: kind, cnt[1]: out_blks, cnt[2]: k_blks, cnt[3]: emit_rounds, cnt[4]: x_blocks,
// cnt[5]: tail_rounds, cnt[6]: col, cnt[7]: core, cnt[8]: run, cnt[9]: fmt, cnt[10]: att_past,
// cnt[11]: peer_en, cnt[12]: pre_x_cnt, cnt[13]: pre_flags
D_COLD void D_SYM(dense_plan)(int32_t *cnt, int32_t ph, int32_t kinds0, int32_t kinds1, int32_t ntok,
                              int32_t ph_flags) {
  const int col = cnt[6];
  const int core = cnt[7];
  const int k = ((ph < 8 ? (kinds0 >> (4 * ph)) : (kinds1 >> (4 * (ph - 8)))) & 0xF);
  const int odd_k = (core >= 2) ? 1 : 0;
  cnt[0] = k;
  cnt[8] = 1;
  cnt[9] = 0;
  cnt[11] = 0;
  cnt[12] = 0;
  cnt[13] = ph_flags;

  if (k == K_QKV) {
    const int kbs = DL_H_PAD / DL_KT;
    cnt[1] = DL_CB_QKV;
    cnt[2] = kbs / 2 + ((kbs & 1) && !odd_k ? 1 : 0);
    cnt[3] = 1;
    cnt[4] = 0;
    cnt[5] = DL_CB_H; // y_r1 (DL_CB_H * 16 bf16 per core)
    cnt[9] = D_ATTN_FMT;
    cnt[11] = 1;
    const int embed_only = ph_flags & 1;
    cnt[12] = (embed_only ? 2 : (D_SANDWICH ? 4 : 3)) + DL_QKV_BIAS_CHUNKS;
  } else if (k == K_ATT) {
    const int active = ((col % DL_COLS_PER_KV) == 0) ? 1 : 0;
    const int sliding = (ph_flags & 2) != 0;
    int past = ntok - 1;
    if (sliding && D_WIN > 0 && past > D_WIN)
      past = D_WIN;
    const int kblocks = active ? (past > 0 ? (past - 1) / DL_TOK + 1 : 1) : 0;
    cnt[8] = active;
    cnt[1] = active ? 1 : 0;
    cnt[2] = 0;
    cnt[3] = active ? 4 : 0;
    cnt[4] = 2 * kblocks;
    cnt[5] = active ? DL_ATT_EMITS : 0;
    cnt[10] = past;
    cnt[14] = kblocks;
  } else if (k == K_OUT) {
    const int kbs = DL_ATT_IN_PAD / DL_KT;
    cnt[1] = DL_CB_H;
    cnt[2] = kbs / 2 + ((kbs & 1) && !odd_k ? 1 : 0);
    cnt[3] = 1;
    cnt[4] = 0;
    cnt[5] = 0;
    cnt[9] = D_ATTN_FMT;
    cnt[11] = 1;
  } else if (k == K_GLU) {
    const int kbs = DL_H_PAD / DL_KT;
    cnt[1] = 2 * DL_CB_INTER;
    cnt[2] = kbs / 2 + ((kbs & 1) && !odd_k ? 1 : 0);
    cnt[3] = 0; // set per-o by dense_peer_rx (o & 1)
    cnt[4] = 0;
    cnt[5] = DL_CB_H; // y_r2
    cnt[9] = D_MLP_FMT;
    cnt[11] = 1;
    cnt[12] = D_SANDWICH ? 4 : 3;
    cnt[14] = 0; // reset dn_idx
  } else if (k == K_DOWN_PART0 || k == K_DOWN_PART || k == K_DOWN) {
    const int idx = (k == K_DOWN_PART0) ? 0 : cnt[14];
    const int chunk_k = DL_DN_PLAN.k[idx];
    const int kbs = chunk_k / DL_KT;
    cnt[1] = DL_CB_H;
    cnt[2] = kbs / 2 + ((kbs & 1) && !odd_k ? 1 : 0);
    cnt[3] = (k == K_DOWN) ? 1 : 0;
    cnt[4] = 0;
    cnt[5] = 0;
    cnt[9] = D_MLP_FMT;
    cnt[11] = (k == K_DOWN) ? 1 : 0;
    cnt[12] = 0;
    cnt[14] = idx + 1;
  } else if (k == K_H) {
    const int kbs = DL_H_PAD / DL_KT;
    cnt[1] = D_HOUTS;
    cnt[2] = kbs / 2 + ((kbs & 1) && !odd_k ? 1 : 0);
    cnt[3] = 1;
    cnt[4] = 0;
    cnt[5] = 0;
    cnt[9] = D_HEAD_FMT;
    cnt[11] = 1;
    cnt[12] = D_SANDWICH ? 4 : 3;
  }
}

static inline void dl_save_res(dense_state *st, const bf16 *src, const int32_t *cnt) {
  const int col = cnt[6];
  const int core = cnt[7];
  for (int o = 0; o < DL_CB_H; o++)
    aie::store_v(st->res + o * 16, aie::load_v<16>(src + (col * DL_CB_H + o) * 64 + core * 16));
}

D_COLD void D_SYM(dense_pre)(const bf16 *x, dense_state *st, const int32_t *cnt, int32_t idx) {
  const int k = cnt[0];
  if (k == K_QKV || k == K_GLU || k == K_H) {
    const int embed_only = (k == K_QKV) && (cnt[13] & 1);
    if (embed_only) {
      if (idx == 0) {
        dl_save_res(st, x, cnt);
        for (int i = 0; i < DL_H; i += 32)
          aie::store_v(st->x + i, aie::load_v<32>(x + i));
      } else if (idx == 1) {
        dl_scale_row(st->x, x, nullptr, st->x, dl_inv_rms_h(st->x));
        if (DL_H_PAD > DL_H)
          dl_zero_bf16(st->x + DL_H, DL_H_PAD - DL_H);
        dl_sums(st->x, st->sums, DL_H_PAD);
      }
#if D_QKV_BIAS
      else if (k == K_QKV && idx >= 2) {
        const int col = cnt[6];
        const int core = cnt[7];
        const int coff = ((core & 1) * 32) + ((core >> 1) * 16);
        const int ch_lo = (idx - 2) * DL_XO;
        const int ch_hi = ch_lo + DL_XO;
        int dst_o = 0;
        for (int o = 0; o < DL_CB_Q; o++) {
          const int row_base = (col * DL_CB_Q + o) * 64 + coff;
          if (row_base >= ch_lo && row_base < ch_hi)
            aie::store_v(st->qkv_bias + dst_o * 16, aie::load_v<16>(x + row_base - ch_lo));
          dst_o++;
        }
        for (int o = 0; o < DL_CB_KV; o++) {
          const int row_base = DL_AH * DL_D + (col * DL_CB_KV + o) * 64 + coff;
          if (row_base >= ch_lo && row_base < ch_hi)
            aie::store_v(st->qkv_bias + dst_o * 16, aie::load_v<16>(x + row_base - ch_lo));
          dst_o++;
        }
        for (int o = 0; o < DL_CB_KV; o++) {
          const int row_base = (DL_AH + DL_G) * DL_D + (col * DL_CB_KV + o) * 64 + coff;
          if (row_base >= ch_lo && row_base < ch_hi)
            aie::store_v(st->qkv_bias + dst_o * 16, aie::load_v<16>(x + row_base - ch_lo));
          dst_o++;
        }
      }
#endif
    } else {
      if (idx == 0) {
        for (int i = 0; i < DL_H; i += 32)
          aie::store_v(st->x + i, aie::load_v<32>(x + i));
      } else if (idx == 1) {
        if (!D_SANDWICH) {
          const aie::vector<bf16, 32> one = aie::broadcast<bf16, 32>(1.0f);
          for (int i = 0; i < DL_H; i += 32) {
            aie::vector<bf16, 32> r =
                aie::mac(aie::mul(aie::load_v<32>(st->x + i), one), aie::load_v<32>(x + i), one)
                    .template to_vector<bf16>();
            aie::store_v(st->x + i, r);
          }
          dl_save_res(st, st->x, cnt);
        }
      } else if (idx == 2) {
        if (D_SANDWICH) {
          const aie::vector<bf16, 32> one = aie::broadcast<bf16, 32>(1.0f);
          for (int i = 0; i < DL_H; i += 32) {
            aie::vector<bf16, 32> r =
                aie::mac(aie::mul(aie::load_v<32>(st->x + i), one), aie::load_v<32>(x + i), one)
                    .template to_vector<bf16>();
            aie::store_v(st->x + i, r);
          }
          dl_save_res(st, st->x, cnt);
        } else {
          dl_scale_row(st->x, x, nullptr, st->x, dl_inv_rms_h(st->x));
          if (DL_H_PAD > DL_H)
            dl_zero_bf16(st->x + DL_H, DL_H_PAD - DL_H);
          dl_sums(st->x, st->sums, DL_H_PAD);
        }
      } else if (idx == 3) {
        if (D_SANDWICH) {
          dl_scale_row(st->x, x, nullptr, st->x, dl_inv_rms_h(st->x));
          if (DL_H_PAD > DL_H)
            dl_zero_bf16(st->x + DL_H, DL_H_PAD - DL_H);
          dl_sums(st->x, st->sums, DL_H_PAD);
        }
#if D_QKV_BIAS
        else if (k == K_QKV && idx >= 3) {
          const int col = cnt[6];
          const int core = cnt[7];
          const int coff = ((core & 1) * 32) + ((core >> 1) * 16);
          const int ch_lo = (idx - 3) * DL_XO;
          const int ch_hi = ch_lo + DL_XO;
          int dst_o = 0;
          for (int o = 0; o < DL_CB_Q; o++) {
            const int row_base = (col * DL_CB_Q + o) * 64 + coff;
            if (row_base >= ch_lo && row_base < ch_hi)
              aie::store_v(st->qkv_bias + dst_o * 16, aie::load_v<16>(x + row_base - ch_lo));
            dst_o++;
          }
          for (int o = 0; o < DL_CB_KV; o++) {
            const int row_base = DL_AH * DL_D + (col * DL_CB_KV + o) * 64 + coff;
            if (row_base >= ch_lo && row_base < ch_hi)
              aie::store_v(st->qkv_bias + dst_o * 16, aie::load_v<16>(x + row_base - ch_lo));
            dst_o++;
          }
          for (int o = 0; o < DL_CB_KV; o++) {
            const int row_base = (DL_AH + DL_G) * DL_D + (col * DL_CB_KV + o) * 64 + coff;
            if (row_base >= ch_lo && row_base < ch_hi)
              aie::store_v(st->qkv_bias + dst_o * 16, aie::load_v<16>(x + row_base - ch_lo));
            dst_o++;
          }
        }
#endif
      }
      if (D_SANDWICH && idx == 1) {
        dl_scale_row(st->x, x, nullptr, st->x, dl_inv_rms_h(st->x));
      }
    }
  }
}

D_COLD void D_SYM(dense_begin)(const bf16 *x, dense_state *st, const int32_t *cnt) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const int k = cnt[0];
  if (k == K_QKV || k == K_GLU || k == K_H) {
    dl_zero<DL_MT>(st->acc);
  } else if (k == K_OUT) {
    for (int i = 0; i < DL_ATT_IN; i += 32)
      aie::store_v(st->x + i, aie::load_v<32>(x + i));
    if (DL_ATT_IN_PAD > DL_ATT_IN)
      dl_zero_bf16(st->x + DL_ATT_IN, DL_ATT_IN_PAD - DL_ATT_IN);
    dl_sums(st->x, st->sums, DL_ATT_IN_PAD);
    dl_zero<DL_MT>(st->acc);
  } else if (k == K_DOWN_PART0 || k == K_DOWN_PART || k == K_DOWN) {
    const int idx = (cnt[14] > 0) ? (cnt[14] - 1) : 0;
    const int take = DL_DN_PLAN.k[idx];
    for (int i = 0; i < take; i += 32)
      aie::store_v(st->x + i, aie::load_v<32>(x + i));
    dl_sums(st->x, st->sums, take);
    if (k == K_DOWN_PART0) {
      for (int o = 0; o < DL_CB_H; o++)
        dl_zero<DL_MT>(st->acc_dn[o]);
    } else if (k == K_DOWN) {
      if (DL_DN_PLAN.count == 1) {
        dl_zero<DL_MT>(st->acc);
      } else {
        for (int i = 0; i < DL_MT; i += 16)
          aie::store_v(st->acc + i, aie::load_v<16>(st->acc_dn[0] + i));
      }
    }
  }
#if D_ATT
  else if (k == K_ATT) {
    dl_attend_begin(x, st, cnt);
  }
#endif
}

D_COLD void D_SYM(dense_block)(const uint8_t *blk, const bf16 *x, dense_state *st, const int32_t *cnt,
                               int32_t o, int32_t b) {
  (void)x;
  aie::set_rounding(aie::rounding_mode::conv_even);
  const int k = cnt[0];
  const int odd_core = (cnt[7] >= 2) ? 1 : 0;
  const int real_kb = 2 * b + odd_core;
  if (k == K_DOWN_PART0 || k == K_DOWN_PART) {
    dl_acc_fmt(cnt[9], blk, st->x + real_kb * DL_KT, st->sums + real_kb * (DL_KT / 32), st->acc_dn[o]);
    return;
  }
  if (b == 0 && o > 0) {
    if (k == K_DOWN && DL_DN_PLAN.count > 1) {
      for (int i = 0; i < DL_MT; i += 16)
        aie::store_v(st->acc + i, aie::load_v<16>(st->acc_dn[o] + i));
    } else {
      dl_zero<DL_MT>(st->acc);
    }
  }
  dl_acc_fmt(cnt[9], blk, st->x + real_kb * DL_KT, st->sums + real_kb * (DL_KT / 32), st->acc);
}

D_COLD void D_SYM(dense_peer_tx)(const dense_state *st, const int32_t *cnt, int32_t o, float *ptx) {
  (void)cnt;
  (void)o;
  aie::store_v(ptx, aie::load_v<16>(st->acc));
  aie::store_v(ptx + 16, aie::load_v<16>(st->acc + 16));
}

D_COLD void D_SYM(dense_peer_rx)(dense_state *st, int32_t *cnt, int32_t o, const float *prx) {
  const int odd_core = (cnt[7] >= 2) ? 1 : 0;
  const int half = odd_core ? 16 : 0;
  const aie::vector<float, 16> sum =
      aie::add(aie::accum<accfloat, 16>(aie::load_v<16>(st->acc + half)),
               aie::accum<accfloat, 16>(aie::load_v<16>(prx + half)))
          .template to_vector<float>();
  if (cnt[0] == K_GLU) {
    if ((o & 1) == 0) {
      aie::accum<accfloat, 16> ga;
      ga.from_vector(sum);
      aie::store_v(st->glu_out, ga.template to_vector<bf16>());
      cnt[3] = 0;
    } else {
      aie::accum<accfloat, 16> ga;
      ga.from_vector(aie::load_v<16>(st->glu_out));
      const aie::vector<float, 16> gv = ga.template to_vector<float>();
      const aie::accum<accfloat, 16> ea(dl_exp16(aie::mul(gv, -1.0f).template to_vector<float>()));
      const aie::vector<float, 16> d =
          aie::add(ea, aie::accum<accfloat, 16>(aie::broadcast<float, 16>(1.0f)))
              .template to_vector<float>();
      const aie::vector<float, 16> si = aie::mul(gv, aie::inv(d)).template to_vector<float>();
      aie::accum<accfloat, 16> oa;
      oa.from_vector(aie::mul(si, sum).template to_vector<float>());
      aie::store_v(st->glu_out, oa.template to_vector<bf16>());
      cnt[3] = 1;
    }
    return;
  }
  aie::store_v(st->acc, sum);
}

D_COLD void D_SYM(dense_emit)(const dense_state *st, const bf16 *x, const int32_t *cnt, int32_t o,
                              int32_t q, bf16 *y) {
  (void)x;
  const int k = cnt[0];
#if D_ATT
  if (k == K_ATT) {
    const int c = cnt[7];
    const bf16 *src = (q < 2) ? (st->att.kcur + c * 32 + q * 16)
                              : (st->att.vcur + c * 32 + (q - 2) * 16);
    aie::store_v(y, aie::load_v<16>(src));
    return;
  }
#endif
  if (k == K_GLU) {
    aie::store_v(y, aie::load_v<16>(st->glu_out));
    return;
  }
  aie::vector<float, 16> v = aie::load_v<16>(st->acc);
#if D_QKV_BIAS
  if (k == K_QKV) {
    aie::accum<accfloat, 16> ba;
    ba.from_vector(aie::load_v<16>(st->qkv_bias + o * 16));
    v = aie::add(aie::accum<accfloat, 16>(v), ba).template to_vector<float>();
  }
#endif
  (void)o;
  (void)q;
  aie::accum<accfloat, DL_PR> va;
  va.from_vector(v);
  aie::store_v(y, va.template to_vector<bf16>());
}

D_COLD void D_SYM(dense_xblock)(const bf16 *x, dense_state *st, const int32_t *cnt, int32_t b) {
#if D_ATT
  if (cnt[0] == K_ATT) {
    const int kblocks = cnt[14];
    if (b < kblocks)
      dl_attend_k_block(x, st, cnt, b, cnt[10] - b * DL_TOK);
    else {
      const int vb = b - kblocks;
      dl_attend_v_block(x, st, cnt, vb, cnt[10] - vb * DL_TOK);
    }
  }
#else
  (void)x;
  (void)st;
  (void)cnt;
  (void)b;
#endif
}

D_COLD void D_SYM(dense_tail)(const dense_state *st, const int32_t *cnt, int32_t q, bf16 *y) {
  const int k = cnt[0];
#if D_ATT
  if (k == K_ATT) {
    const int core = cnt[7];
    if (DL_Q_PER_KV == 2) {
      const int half_off = (core & 1) * 64 + q * 16;
      const float inv_l = aie::inv(aie::broadcast<float, 16>(st->att.l[0])).get(0);
      const aie::vector<float, 16> ov =
          aie::mul(aie::load_v<16>(st->att.o[0] + half_off), inv_l).template to_vector<float>();
      aie::accum<accfloat, 16> oa;
      oa.from_vector(ov);
      aie::store_v(y, oa.template to_vector<bf16>());
    } else {
      const int ch = q / 8;
      const int qq = q % 8;
      const int h = ch * 4 + core;
      if (h < DL_Q_PER_KV) {
        const float inv_l = aie::inv(aie::broadcast<float, 16>(st->att.l[ch])).get(0);
        const aie::vector<float, 16> ov =
            aie::mul(aie::load_v<16>(st->att.o[ch] + qq * 16), inv_l).template to_vector<float>();
        aie::accum<accfloat, 16> oa;
        oa.from_vector(ov);
        aie::store_v(y, oa.template to_vector<bf16>());
      } else {
        aie::store_v(y, aie::zeros<bf16, 16>());
      }
    }
    return;
  }
#endif
  (void)k;
  aie::store_v(y, aie::load_v<16>(st->res + q * 16));
}

} // extern "C"
