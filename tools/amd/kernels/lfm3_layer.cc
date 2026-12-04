//===- lfm3_layer.cc - LFM3 single-row decode step on one array -*- C++ -*-===//
//
// Every operator of an LFM3 decode layer (+ lm_head) as phases of one core
// program on 8 columns x 4 core rows, so the array is configured once per token.
// Modeled directly after tools/amd/kernels/gptoss_layer.cc.
//
// Core frame:
//   plan   unpacks phase counts into cnt[0..11]
//   begin  on x's first object (L3_XO bf16)
//   block  on each weight block (5504 bytes: q8x or q4nx<32,256>)
//   emit   an output object (16 bf16) per emit round after an out-block
//   xblock on each further x object (16384 bytes)
//   tail   an output object (16 bf16) at the phase's end
//
// Phases (4-bit kind codes packed into RTP words):
//   K_IN   (1): SandwichAdd/embed_norm + in_proj (q8x, 6 out_blks x 13) + emit r
//   K_CONV (2): ShortConv step (taps + state read/write + out)
//   K_OUT  (3): out_proj or o_proj (q8x, 2 out_blks x 13)
//   K_QKV  (4): SandwichAdd + qkv_proj (q8x, 3 out_blks x 13) + emit r, hn
//   K_ATT  (5): [Cols 0,2,4,6] q/k norm + RoPE + gate_proj + KV append + MHA
//   K_GLU  (6): SandwichAdd + mlp.gu paired [gate_16, up_16] (15 pairs x 8) + emit r
//   K_DOWN (7): mlp.down_proj (q4nx, 2 pairs x 30)
//   K_H    (8): final SandwichAdd + lm_head (q4nx, 125 col_blks x 4, even/odd k)
//===----------------------------------------------------------------------===//

#include "utils.h"

#include "common/f32_split.h"
#include "common/scalar_f32.h"

#include <stdint.h>

#ifndef LFM3_EPS
#define LFM3_EPS 1e-5f
#endif
#ifndef LFM3_TAG
#define LFM3_TAG base
#endif
#ifndef LFM3_ROWS
#define LFM3_ROWS 1
#endif
#ifndef LFM3_CONV
#define LFM3_CONV 1
#endif
#ifndef LFM3_HEAD
#define LFM3_HEAD 1
#endif
#ifndef LFM3_ONLY_ATT
#define LFM3_ONLY_ATT 0
#endif

#define LFM3_CAT2(a, b) a##_##b
#define LFM3_CAT(a, b) LFM3_CAT2(a, b)
#define LFM3_SYM(name) LFM3_CAT(LFM3_TAG, name)

#define L3_COLD __attribute__((minsize))
#define L3_COLD_FN __attribute__((noinline, minsize))

constexpr int L3_H = 2048;       // hidden_size
constexpr int L3_QKP = 2080;     // L3_H rounded up to 13 * 160 for q8x
constexpr int L3_INTER = 7680;   // intermediate_size
constexpr int L3_MT = 32;        // rows per block
constexpr int L3_PR = 16;        // strip rows / Y_MT
constexpr int L3_KT = 256;       // q4nx block K
constexpr int L3_QKT = 160;      // q8x block K
constexpr int L3_G = 4;          // KV heads
constexpr int L3_D = 128;        // head_dim
constexpr int L3_CONV_K = 7;     // conv_L_cache
constexpr int L3_CONV_W = 64;    // channels per core (2048 / 32)
constexpr int L3_WIN = 255;      // past positions in sliding_window = 256
constexpr int L3_TOK = 32;       // KV tokens per x object (32 * 2 * 128 bf16 = 8192)
constexpr int L3_XO = 8192;      // x object bf16 elements (16384 bytes)
constexpr int L3_HOUTS = 250;    // lm_head column blocks per column (128000 / 64 / 8)
constexpr int L3_ROWS = LFM3_ROWS;

enum { K_IN = 1, K_CONV = 2, K_OUT = 3, K_QKV = 4, K_ATT = 5, K_GLU = 6, K_DOWN = 7, K_H = 8 };

struct q8x_blk_t {
  bf16 scales[(L3_QKT / 32) * L3_MT]; // 160 bf16 = 320 B
  int8_t qs[L3_MT * L3_QKT];          // 5120 B
  bf16 bias[L3_MT];                   // 64 B (zeros)
};
static_assert(sizeof(q8x_blk_t) == 5504, "q8x block bytes");

struct q4nx_blk_t {
  bf16 scales[(L3_KT / 32) * L3_MT];
  bf16 mins[(L3_KT / 32) * L3_MT];
  uint8_t qs[L3_MT * L3_KT / 2];
};
static_assert(sizeof(q4nx_blk_t) == 5120, "q4nx block bytes");

#if LFM3_ROWS == 1
struct lfm3_state {
  alignas(64) float acc[L3_MT];       // 128 B
  alignas(64) bf16 x[2112];           // 4224 B (holds L3_QKP = 2080 bf16, 64B aligned)
  alignas(64) bf16 res[64];           // 128 B (core's 64-elem residual slice)
  alignas(64) bf16 hn[64];            // 128 B (core's 64-elem normed input slice)
  alignas(64) bf16 sums[256];         // 512 B (up to 7680 / 32 = 240 group sums)
  alignas(64) bf16 glu_out[16];       // 32 B (even-o SiLU*u held until odd-o emit)
  union {
    struct {
      alignas(64) bf16 taps[L3_CONV_K][L3_CONV_W]; // 896 B
      alignas(64) bf16 hist[L3_CONV_K - 1][L3_CONV_W]; // 768 B
      alignas(64) bf16 b[L3_CONV_W], c[L3_CONV_W], xv[L3_CONV_W], out[L3_CONV_W]; // 512 B
    } conv; // 2176 B
#ifdef LFM3_ATT
    struct {
      alignas(64) bf16 q[L3_D];       // 256 B
      alignas(64) bf16 kcur[L3_D];    // 256 B
      alignas(64) bf16 vcur[L3_D];    // 256 B
      alignas(64) float o[L3_D];      // 512 B
      float m;
      float l;
      float gate;
      float pad0;
    } att; // 1296 B
#endif
  };
};
static_assert(sizeof(lfm3_state) <= 8192, "iron_lfm3_layer.py st_t");
#else
struct lfm3_state {
  alignas(64) float acc[4][L3_ROWS][L3_MT];          // 1536 B (R=3; 4 o-blocks for K_DOWN)
  alignas(64) bf16 x[L3_ROWS][2112];                 // 12672 B
  alignas(64) bf16 res[L3_ROWS][64];                 // 384 B
  alignas(64) bf16 hn[L3_ROWS][64];                  // 384 B
  alignas(64) bf16 sums[L3_ROWS][256];               // 1536 B
  alignas(64) bf16 glu_out[L3_ROWS][16];             // 96 B
  union {
    struct {
      alignas(64) bf16 taps[L3_CONV_K][L3_CONV_W];
      alignas(64) bf16 hist[L3_CONV_K - 1][L3_CONV_W];
      alignas(64) bf16 hist_r[L3_ROWS - 1][L3_CONV_K - 1][L3_CONV_W];
      alignas(64) bf16 b[L3_ROWS][L3_CONV_W], c[L3_ROWS][L3_CONV_W], xv[L3_ROWS][L3_CONV_W], out[L3_ROWS][L3_CONV_W];
    } conv;
#ifdef LFM3_ATT
    struct {
      alignas(64) bf16 q[L3_ROWS][L3_D];
      alignas(64) bf16 kcur[L3_ROWS][L3_D];
      alignas(64) bf16 vcur[L3_ROWS][L3_D];
      alignas(64) float o[L3_ROWS][L3_D];
      float m[L3_ROWS];
      float l[L3_ROWS];
      float gate[L3_ROWS];
    } att;
#endif
  };
};
static_assert(sizeof(lfm3_state) <= 22528, "iron_lfm3_layer.py st_t (R>1)");
#endif

namespace {

#if LFM3_ROWS == 1
// Unrolled q4nx block accumulate (modeled after flm_gemma4/q4nx.h).
__attribute__((noinline)) void lfm3_acc_q4(const q4nx_blk_t *A, const bf16 *B, const bf16 *sums, float *c) {
  const uint8_t *codes = A->qs;
  AIE_LOOP_RANGE(L3_MT / L3_PR, L3_MT / L3_PR)
  for (int row = 0; row < L3_MT; row += L3_PR) {
    aie::accum<accfloat, L3_PR> c_accum;
    c_accum.from_vector(aie::load_v<L3_PR>(c + row));
    const bf16 *it_B = B;
    uint32_t scale_offset = row;
    AIE_LOOP_RANGE(L3_KT / 32, L3_KT / 32)
    for (int sub = 0; sub < L3_KT / 32; sub++) {
      const aie::vector<bf16, 32> b_col = aie::load_v<32>(it_B);
      it_B += 32;
      const aie::vector<bf16, L3_PR> a_scales = aie::load_v<L3_PR>(A->scales + scale_offset);
      const aie::vector<bf16, L3_PR> a_mins = aie::load_v<L3_PR>(A->mins + scale_offset);
      scale_offset += L3_MT;
      aie::vector<bf16, L3_PR * 8> a_bf16[4];
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
        aie::accum<accfloat, L3_PR * 8> acc;
        acc.from_vector(aie::to_float(aie::load_v<L3_PR * 8>(reinterpret_cast<const uint4 *>(codes)), 0));
        codes += L3_PR * 4;
        a_bf16[sv] = acc.template to_vector<bf16>();
      }
      aie::accum<accfloat, L3_PR> t = aie::mul(a_bf16[0].extract<L3_PR>(0), b_col.get(0));
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
#pragma clang loop unroll(full)
        for (int cc = 0; cc < 8; cc++) {
          if (sv == 0 && cc == 0)
            continue;
          t = aie::mac(t, a_bf16[sv].extract<L3_PR>(cc), b_col.get(sv * 8 + cc));
        }
      }
      c_accum = aie::mac(c_accum, t.template to_vector<bf16>(), a_scales);
      c_accum = aie::mac(c_accum, a_mins, sums[sub]);
    }
    aie::store_v(c + row, c_accum.template to_vector<float>());
  }
}

// Unrolled q8x block accumulate (modeled after tools/amd/kernels/q8_mv.cc).
__attribute__((noinline)) void lfm3_acc_q8(const q8x_blk_t *A, const bf16 *B, float *c) {
  const int8_t *codes = A->qs;
  AIE_LOOP_RANGE(L3_MT / L3_PR, L3_MT / L3_PR)
  for (int row = 0; row < L3_MT; row += L3_PR) {
    aie::accum<accfloat, L3_PR> c_accum;
    c_accum.from_vector(aie::load_v<L3_PR>(c + row));
    const bf16 *it_B = B;
    uint32_t scale_offset = row;
    AIE_LOOP_RANGE(L3_QKT / 32, L3_QKT / 32)
    for (int sub = 0; sub < L3_QKT / 32; sub++) {
      const aie::vector<bf16, 32> b_col = aie::load_v<32>(it_B);
      it_B += 32;
      const aie::vector<bf16, L3_PR> a_scales = aie::load_v<L3_PR>(A->scales + scale_offset);
      scale_offset += L3_MT;
      aie::vector<bf16, L3_PR * 8> a_bf16[4];
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
        aie::accum<accfloat, L3_PR * 8> acc;
        acc.from_vector(aie::to_float(aie::load_v<L3_PR * 8>(codes), 0));
        codes += L3_PR * 8;
        a_bf16[sv] = acc.template to_vector<bf16>();
      }
      aie::accum<accfloat, L3_PR> t = aie::mul(a_bf16[0].extract<L3_PR>(0), b_col.get(0));
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
#pragma clang loop unroll(full)
        for (int cc = 0; cc < 8; cc++) {
          if (sv == 0 && cc == 0)
            continue;
          t = aie::mac(t, a_bf16[sv].extract<L3_PR>(cc), b_col.get(sv * 8 + cc));
        }
      }
      const aie::vector<bf16, L3_PR> hi = t.template to_vector<bf16>();
      const aie::vector<bf16, L3_PR> lo = aie::mac(t, hi, bf16(-1.0f)).template to_vector<bf16>();
      c_accum = aie::mac(c_accum, hi, a_scales);
      c_accum = aie::mac(c_accum, lo, a_scales);
    }
    aie::store_v(c + row, c_accum.template to_vector<float>());
  }
}
#else
#if !LFM3_ONLY_ATT
#if LFM3_ROWS > 1 && defined(LFM3_ATT)
#endif
__attribute__((noinline)) void lfm3_acc_q4_r(const q4nx_blk_t *A, const bf16 *B, int b_stride,
                                             const bf16 *sums, int s_stride, float *c, int c_stride) {
  const uint8_t *codes = A->qs;
  AIE_LOOP_RANGE(L3_MT / L3_PR, L3_MT / L3_PR)
  for (int row = 0; row < L3_MT; row += L3_PR) {
    aie::accum<accfloat, L3_PR> c_accum[L3_ROWS];
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++)
      c_accum[r].from_vector(aie::load_v<L3_PR>(c + r * c_stride + row));
    uint32_t scale_offset = row;
    AIE_LOOP_RANGE(L3_KT / 32, L3_KT / 32)
    for (int sub = 0; sub < L3_KT / 32; sub++) {
      aie::vector<bf16, 32> b_col[L3_ROWS];
#pragma clang loop unroll(disable)
      for (int r = 0; r < L3_ROWS; r++)
        b_col[r] = aie::load_v<32>(B + r * b_stride + sub * 32);
      const aie::vector<bf16, L3_PR> a_scales = aie::load_v<L3_PR>(A->scales + scale_offset);
      const aie::vector<bf16, L3_PR> a_mins = aie::load_v<L3_PR>(A->mins + scale_offset);
      scale_offset += L3_MT;
      aie::accum<accfloat, L3_PR> t[L3_ROWS];
#pragma clang loop unroll(disable)
      for (int r = 0; r < L3_ROWS; r++)
        t[r] = aie::zeros<accfloat, L3_PR>();
#ifdef LFM3_ATT
#pragma clang loop unroll(disable)
#else
#pragma clang loop unroll(full)
#endif
      for (int sv = 0; sv < 4; sv++) {
        aie::accum<accfloat, L3_PR * 8> acc;
        acc.from_vector(aie::to_float(aie::load_v<L3_PR * 8>(reinterpret_cast<const uint4 *>(codes)), 0));
        codes += L3_PR * 4;
        const aie::vector<bf16, L3_PR * 8> a_bf16 = acc.template to_vector<bf16>();
        for (int r = 0; r < L3_ROWS; r++) {
#pragma clang loop unroll(full)
          for (int cc = 0; cc < 8; cc++)
            t[r] = aie::mac(t[r], a_bf16.extract<L3_PR>(cc), b_col[r].get(sv * 8 + cc));
        }
      }
#pragma clang loop unroll(disable)
      for (int r = 0; r < L3_ROWS; r++) {
        c_accum[r] = aie::mac(c_accum[r], t[r].template to_vector<bf16>(), a_scales);
        c_accum[r] = aie::mac(c_accum[r], a_mins, sums[r * s_stride + sub]);
      }
    }
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++)
      aie::store_v(c + r * c_stride + row, c_accum[r].template to_vector<float>());
  }
}

__attribute__((noinline)) void lfm3_acc_q8_r(const q8x_blk_t *A, const bf16 *B, int b_stride, float *c, int c_stride) {
  const int8_t *codes = A->qs;
  AIE_LOOP_RANGE(L3_MT / L3_PR, L3_MT / L3_PR)
  for (int row = 0; row < L3_MT; row += L3_PR) {
    aie::accum<accfloat, L3_PR> c_accum[L3_ROWS];
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++)
      c_accum[r].from_vector(aie::load_v<L3_PR>(c + r * c_stride + row));
    uint32_t scale_offset = row;
    AIE_LOOP_RANGE(L3_QKT / 32, L3_QKT / 32)
    for (int sub = 0; sub < L3_QKT / 32; sub++) {
      aie::vector<bf16, 32> b_col[L3_ROWS];
#pragma clang loop unroll(disable)
      for (int r = 0; r < L3_ROWS; r++)
        b_col[r] = aie::load_v<32>(B + r * b_stride + sub * 32);
      const aie::vector<bf16, L3_PR> a_scales = aie::load_v<L3_PR>(A->scales + scale_offset);
      scale_offset += L3_MT;
      aie::accum<accfloat, L3_PR> t[L3_ROWS];
#pragma clang loop unroll(disable)
      for (int r = 0; r < L3_ROWS; r++)
        t[r] = aie::zeros<accfloat, L3_PR>();
#ifdef LFM3_ATT
#pragma clang loop unroll(disable)
#else
#pragma clang loop unroll(full)
#endif
      for (int sv = 0; sv < 4; sv++) {
        aie::accum<accfloat, L3_PR * 8> acc;
        acc.from_vector(aie::to_float(aie::load_v<L3_PR * 8>(codes), 0));
        codes += L3_PR * 8;
        const aie::vector<bf16, L3_PR * 8> a_bf16 = acc.template to_vector<bf16>();
        for (int r = 0; r < L3_ROWS; r++) {
#pragma clang loop unroll(full)
          for (int cc = 0; cc < 8; cc++)
            t[r] = aie::mac(t[r], a_bf16.extract<L3_PR>(cc), b_col[r].get(sv * 8 + cc));
        }
      }
#pragma clang loop unroll(disable)
      for (int r = 0; r < L3_ROWS; r++) {
        const aie::vector<bf16, L3_PR> hi = t[r].template to_vector<bf16>();
        const aie::vector<bf16, L3_PR> lo = aie::mac(t[r], hi, bf16(-1.0f)).template to_vector<bf16>();
        c_accum[r] = aie::mac(c_accum[r], hi, a_scales);
        c_accum[r] = aie::mac(c_accum[r], lo, a_scales);
      }
    }
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++)
      aie::store_v(c + r * c_stride + row, c_accum[r].template to_vector<float>());
  }
}
#endif
#endif

// Fast 32-lane exponential (from gptoss_layer.cc). Shared by GLU and ATT softmax/gate.
__attribute__((noinline)) aie::vector<float, 32> lfm3_exp32(aie::vector<float, 32> d) {
  using acc_t = aie::accum<accfloat, 32>;
  using bf_t = aie::vector<bf16, 32>;
  auto acc = [](float c) { return acc_t(aie::broadcast<float, 32>(c)); };
  const acc_t da(aie::min(aie::max(d, aie::broadcast<float, 32>(-80.0f)), aie::broadcast<float, 32>(80.0f)));
  const bf_t hi = da.template to_vector<bf16>();
  const bf_t lo = aie::msc(da, hi, bf16(1.0f)).template to_vector<bf16>();
  acc_t t = aie::mul(lo, bf16(1.4375f));
  t = aie::mac(t, hi, bf16(0.00519504f));
  t = aie::mac(t, hi, bf16(1.4375f));
  const aie::vector<float, 32> magic = aie::broadcast<float, 32>(12582912.0f);
  const aie::vector<float, 32> tm = aie::add(t.template to_vector<float>(), magic);
  const bf_t k = acc_t(aie::sub(tm, magic)).template to_vector<bf16>();
  const acc_t f = aie::msc(t, k, bf16(1.0f));
  const bf_t f_hi = f.template to_vector<bf16>();
  const bf_t f_lo = aie::msc(f, f_hi, bf16(1.0f)).template to_vector<bf16>();
  acc_t p = aie::mac(acc(0.0559063815f), f_hi, bf16(0.009582519f));
#pragma clang loop unroll(disable)
  for (int i = 0; i < 3; i++) {
    static const float c[3] = {0.240241051f, 0.693124175f, 1.0f};
    const bf_t p_hi = p.template to_vector<bf16>();
    const bf_t p_lo = aie::msc(p, p_hi, bf16(1.0f)).template to_vector<bf16>();
    acc_t q = aie::mac(acc(c[i]), p_hi, f_hi);
    q = aie::mac(q, p_hi, f_lo);
    p = aie::mac(q, p_lo, f_hi);
  }
  const aie::vector<int32_t, 32> ki = aie::sub(tm.template cast_to<int32_t>(), aie::broadcast<int32_t, 32>(0x4b400000));
  return aie::add(p.template to_vector<float>().template cast_to<int32_t>(),
                  aie::mul(ki, int32_t(1 << 23)).template to_vector<int32_t>())
      .template cast_to<float>();
}

static inline aie::vector<float, 16> lfm3_exp16(aie::vector<float, 16> d) {
  return lfm3_exp32(aie::concat(d, d)).template extract<16>(0);
}

static inline float scalar_fma(float a, float b, float c) {
  aie::accum<accfloat, 16> acc;
  acc.from_vector(aie::broadcast<float, 16>(c));
  return aie::mac(acc, aie::broadcast<float, 16>(a), b).to_vector<float>()[0];
}

static inline float lfm3_inv_rms_2048(const bf16 *v) {
  aie::accum<accfloat, 32> sq = aie::zeros<accfloat, 32>();
  for (int i = 0; i < L3_H; i += 32) {
    const aie::vector<bf16, 32> x = aie::load_v<32>(v + i);
    sq = aie::mac_square(sq, x);
  }
  const float ms = aie::reduce_add(sq.template to_vector<float>());
  return scalar_invsqrt(scalar_fma(ms, 1.0f / L3_H, LFM3_EPS));
}

#if !LFM3_ONLY_ATT
L3_COLD_FN void lfm3_scale_row(const bf16 *src, const bf16 *w, const bf16 *add, bf16 *dst, float s) {
  const Limbs<32> sl = bf16_limbs(aie::accum<accfloat, 32>(aie::broadcast<float, 32>(s)));
  const aie::vector<bf16, 32> one = aie::broadcast<bf16, 32>(1.0f);
#pragma clang loop unroll(disable)
  for (int i = 0; i < L3_H; i += 32) {
    aie::vector<bf16, 32> p = mul_limbs(bf16_limbs(mul_limbs(sl, aie::load_v<32>(src + i))), aie::load_v<32>(w + i)).template to_vector<bf16>();
    if (add != nullptr)
      p = aie::mac(aie::mul(p, one), aie::load_v<32>(add + i), one).template to_vector<bf16>();
    aie::store_v(dst + i, p);
  }
}

#if LFM3_ROWS == 1
// Fused SandwichAdd or embed-only RMSNorm (`embed_only == true`).
// x holds [h(2048), r(2048), w_post(2048), w_pre(2048)].
L3_COLD_FN void lfm3_sandwich(const bf16 *x, lfm3_state *st, const int32_t *cnt, bool embed_only, bool save_hn) {
  const bf16 *h = x;
  const bf16 *r = x + L3_H;
  const bf16 *wpost = x + 2 * L3_H;
  const bf16 *wpre = x + 3 * L3_H;
  const int my_off = (cnt[6] * 4 + cnt[7]) * 64;

  if (!embed_only) {
    lfm3_scale_row(h, wpost, r, st->x, lfm3_inv_rms_2048(h));
    for (int i = 0; i < 64; i += 32)
      aie::store_v(st->res + i, aie::load_v<32>(st->x + my_off + i));
    lfm3_scale_row(st->x, wpre, nullptr, st->x, lfm3_inv_rms_2048(st->x));
  } else {
    for (int i = 0; i < 64; i += 32)
      aie::store_v(st->res + i, aie::load_v<32>(r + my_off + i));
    lfm3_scale_row(r, wpre, nullptr, st->x, lfm3_inv_rms_2048(r));
  }
  aie::store_v(st->x + L3_H, aie::zeros<bf16, 32>());
  if (save_hn) {
    for (int i = 0; i < 64; i += 32)
      aie::store_v(st->hn + i, aie::load_v<32>(st->x + my_off + i));
  }
}

L3_COLD_FN void lfm3_conv_step(const bf16 *x, lfm3_state *st, const int32_t *cnt, int32_t b) {
  const int off = (cnt[6] * 4 + cnt[7]) * L3_CONV_W;
  if (b == 0) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < 4; r++)
      for (int i = 0; i < L3_CONV_W; i += 32)
        aie::store_v(st->conv.taps[r] + i, aie::load_v<32>(x + r * L3_H + off + i));
  } else if (b == 1) {
#pragma clang loop unroll(disable)
    for (int r = 1; r < 4; r++)
      for (int i = 0; i < L3_CONV_W; i += 32)
        aie::store_v(st->conv.taps[3 + r] + i, aie::load_v<32>(x + r * L3_H + off + i));
  } else if (b == 2) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < 4; r++)
      for (int i = 0; i < L3_CONV_W; i += 32)
        aie::store_v(st->conv.hist[r] + i, aie::load_v<32>(x + r * L3_H + off + i));
  } else if (b == 3) {
#pragma clang loop unroll(disable)
    for (int r = 2; r < 4; r++)
      for (int i = 0; i < L3_CONV_W; i += 32)
        aie::store_v(st->conv.hist[2 + r] + i, aie::load_v<32>(x + r * L3_H + off + i));
    for (int i = 0; i < L3_CONV_W; i += 32) {
      const aie::vector<bf16, 32> u =
          aie::mul(aie::load_v<32>(st->conv.b + i), aie::load_v<32>(st->conv.xv + i)).template to_vector<bf16>();
      aie::accum<accfloat, 32> acc = aie::mul(aie::load_v<32>(st->conv.taps[L3_CONV_K - 1] + i), u);
#pragma clang loop unroll(disable)
      for (int j = 0; j < L3_CONV_K - 1; j++)
        acc = aie::mac(acc, aie::load_v<32>(st->conv.taps[j] + i), aie::load_v<32>(st->conv.hist[j] + i));
      const aie::vector<bf16, 32> v = acc.template to_vector<bf16>();
      aie::store_v(st->conv.out + i,
                   aie::mul(aie::load_v<32>(st->conv.c + i), v).template to_vector<bf16>());
#pragma clang loop unroll(disable)
      for (int j = 0; j < L3_CONV_K - 2; j++)
        aie::store_v(st->conv.hist[j] + i, aie::load_v<32>(st->conv.hist[j + 1] + i));
      aie::store_v(st->conv.hist[L3_CONV_K - 2] + i, u);
    }
  }
}
#else
// Multi-row SandwichAdd:
// pre_x packet: [h[0..R-1](R*2048), wpost(2048)] -> st->x[r] = rmsnorm(h[r]) * wpost
// begin packet: [r[0..R-1](R*2048), wpre(2048)]
L3_COLD_FN void lfm3_sandwich_pre(const bf16 *x, lfm3_state *st) {
  const bf16 *wpost = x + L3_ROWS * L3_H;
#pragma clang loop unroll(disable)
  for (int r = 0; r < L3_ROWS; r++)
    lfm3_scale_row(x + r * L3_H, wpost, nullptr, st->x[r], lfm3_inv_rms_2048(x + r * L3_H));
}

L3_COLD_FN void lfm3_sandwich_fin(const bf16 *x, lfm3_state *st, const int32_t *cnt, bool embed_only, bool save_hn) {
  const bf16 *wpre = x + L3_ROWS * L3_H;
  const int my_off = (cnt[6] * 4 + cnt[7]) * 64;
#pragma clang loop unroll(disable)
  for (int r = 0; r < L3_ROWS; r++) {
    const bf16 *rr = x + r * L3_H;
    if (!embed_only) {
      const aie::vector<bf16, 32> one = aie::broadcast<bf16, 32>(1.0f);
      for (int i = 0; i < L3_H; i += 32) {
        const aie::vector<bf16, 32> s =
            aie::mac(aie::mul(aie::load_v<32>(st->x[r] + i), one), aie::load_v<32>(rr + i), one)
                .template to_vector<bf16>();
        aie::store_v(st->x[r] + i, s);
      }
      for (int i = 0; i < 64; i += 32)
        aie::store_v(st->res[r] + i, aie::load_v<32>(st->x[r] + my_off + i));
      lfm3_scale_row(st->x[r], wpre, nullptr, st->x[r], lfm3_inv_rms_2048(st->x[r]));
    } else {
      for (int i = 0; i < 64; i += 32)
        aie::store_v(st->res[r] + i, aie::load_v<32>(rr + my_off + i));
      lfm3_scale_row(rr, wpre, nullptr, st->x[r], lfm3_inv_rms_2048(rr));
    }
    aie::store_v(st->x[r] + L3_H, aie::zeros<bf16, 32>());
    if (save_hn) {
      for (int i = 0; i < 64; i += 32)
        aie::store_v(st->hn[r] + i, aie::load_v<32>(st->x[r] + my_off + i));
    }
  }
}

#if LFM3_CONV
L3_COLD_FN void lfm3_conv_step_r(const bf16 *x, lfm3_state *st, const int32_t *cnt, int32_t b) {
  const int off = (cnt[6] * 4 + cnt[7]) * L3_CONV_W;
  if (b == 0) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < 4; r++)
      for (int i = 0; i < L3_CONV_W; i += 32)
        aie::store_v(st->conv.taps[r] + i, aie::load_v<32>(x + r * L3_H + off + i));
  } else if (b == 1) {
#pragma clang loop unroll(disable)
    for (int r = 1; r < 4; r++)
      for (int i = 0; i < L3_CONV_W; i += 32)
        aie::store_v(st->conv.taps[3 + r] + i, aie::load_v<32>(x + r * L3_H + off + i));
  } else if (b == 2) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < 4; r++)
      for (int i = 0; i < L3_CONV_W; i += 32)
        aie::store_v(st->conv.hist[r] + i, aie::load_v<32>(x + r * L3_H + off + i));
  } else if (b == 3) {
#pragma clang loop unroll(disable)
    for (int r = 2; r < 4; r++)
      for (int i = 0; i < L3_CONV_W; i += 32)
        aie::store_v(st->conv.hist[2 + r] + i, aie::load_v<32>(x + r * L3_H + off + i));
#pragma clang loop unroll(disable)
    for (int row = 0; row < L3_ROWS; row++) {
      for (int i = 0; i < L3_CONV_W; i += 32) {
        const aie::vector<bf16, 32> u =
            aie::mul(aie::load_v<32>(st->conv.b[row] + i), aie::load_v<32>(st->conv.xv[row] + i))
                .template to_vector<bf16>();
        aie::accum<accfloat, 32> acc = aie::mul(aie::load_v<32>(st->conv.taps[L3_CONV_K - 1] + i), u);
#pragma clang loop unroll(disable)
        for (int j = 0; j < L3_CONV_K - 1; j++)
          acc = aie::mac(acc, aie::load_v<32>(st->conv.taps[j] + i), aie::load_v<32>(st->conv.hist[j] + i));
        const aie::vector<bf16, 32> v = acc.template to_vector<bf16>();
        aie::store_v(st->conv.out[row] + i,
                     aie::mul(aie::load_v<32>(st->conv.c[row] + i), v).template to_vector<bf16>());
#pragma clang loop unroll(disable)
        for (int j = 0; j < L3_CONV_K - 2; j++)
          aie::store_v(st->conv.hist[j] + i, aie::load_v<32>(st->conv.hist[j + 1] + i));
        aie::store_v(st->conv.hist[L3_CONV_K - 2] + i, u);
      }
      if (row < L3_ROWS - 1) {
        for (int j = 0; j < L3_CONV_K - 1; j++)
          for (int i = 0; i < L3_CONV_W; i += 32)
            aie::store_v(st->conv.hist_r[row][j] + i, aie::load_v<32>(st->conv.hist[j] + i));
      }
    }
  }
}
#endif
#endif

L3_COLD void lfm3_group_sums(const bf16 *v, bf16 *sums, int n) {
  for (int l = 0; l < n / 32; l++)
    sums[l] = bf16(aie::reduce_add(aie::load_v<32>(v + 32 * l)));
}
#endif

#ifdef LFM3_ATT
alignas(64) static constexpr float L3_IDX32[32] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
};

// Head RMSNorm (128 dims) then two_halves RoPE (matches HeadRMSNorm + RoPE).
L3_COLD_FN void lfm3_norm_rope_head(const bf16 *src, const bf16 *nw, const bf16 *ang, bf16 *dst) {
  constexpr int L = 64;
  aie::accum<accfloat, L> acc = aie::zeros<accfloat, L>();
  aie::vector<bf16, L> xv[2];
#pragma clang loop unroll(disable)
  for (int i = 0; i < 2; i++) {
    xv[i] = aie::load_v<L>(src + i * L);
    acc = aie::mac_square(acc, xv[i]);
  }
  const float sum_sq = aie::reduce_add(acc.template to_vector<float>());
  const float inv_rms = scalar_invsqrt(scalar_fma(sum_sq, 1.0f / L3_D, LFM3_EPS));
  aie::accum<accfloat, L> a;
  a.from_vector(aie::broadcast<float, L>(inv_rms));
  const aie::vector<bf16, L> s_hi = a.template to_vector<bf16>();
  const aie::vector<bf16, L> s_lo = aie::msc(a, s_hi, aie::broadcast<bf16, L>(1.0f)).template to_vector<bf16>();

  alignas(64) bf16 nrm[L3_D];
#pragma clang loop unroll(disable)
  for (int i = 0; i < 2; i++) {
    aie::vector<bf16, L> u = aie::mac(aie::mul(xv[i], s_lo), xv[i], s_hi).template to_vector<bf16>();
    aie::store_v(nrm + i * L, aie::mul(u, aie::load_v<L>(nw + i * L)).template to_vector<bf16>());
  }
  // two_halves RoPE: ang[0..127] holds interleaved [cos0, sin0, ...].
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

#if LFM3_ROWS == 1
L3_COLD_FN void lfm3_attend_begin(const bf16 *x, lfm3_state *st, const int32_t *cnt) {
  const int core = cnt[7];
  // x: hn[2048], q[512], kcur[128], vcur[128], w_qn[128], w_kn[128], ang[128]
  for (int i = 0; i < L3_H; i += 32)
    aie::store_v(st->x + i, aie::load_v<32>(x + i));
  const bf16 *qg = x + L3_H;
  const bf16 *kcur = qg + 512;
  const bf16 *vcur = kcur + L3_D;
  const bf16 *wqn = vcur + L3_D;
  const bf16 *wkn = wqn + L3_D;
  const bf16 *ang = wkn + L3_D;

  lfm3_norm_rope_head(qg + core * L3_D, wqn, ang, st->att.q);
  lfm3_norm_rope_head(kcur, wkn, ang, st->att.kcur);
  for (int i = 0; i < L3_D; i += 32)
    aie::store_v(st->att.vcur + i, aie::load_v<32>(vcur + i));

  // Seed online softmax directly with (K_cur, V_cur) at current token.
  aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
  for (int i = 0; i < L3_D; i += 32)
    acc = aie::mac(acc, aie::load_v<32>(st->att.q + i), aie::load_v<32>(st->att.kcur + i));
  const float score0 = scalar_mul(aie::reduce_add(acc.template to_vector<float>()), 0.0883883476f);
  st->att.m = score0;
  st->att.l = 1.0f;
  for (int i = 0; i < L3_D; i += 32) {
    aie::accum<accfloat, 32> vf;
    vf.from_vector(aie::load_v<32>(st->att.vcur + i));
    aie::store_v(st->att.o + i, vf.template to_vector<float>());
  }
}

L3_COLD_FN void lfm3_attend_block(const bf16 *kv, lfm3_state *st, int left) {
  if (left <= 0)
    return;
  if (left > L3_TOK)
    left = L3_TOK;

  const aie::vector<bf16, 32> q0 = aie::load_v<32>(st->att.q + 0);
  const aie::vector<bf16, 32> q1 = aie::load_v<32>(st->att.q + 32);
  const aie::vector<bf16, 32> q2 = aie::load_v<32>(st->att.q + 64);
  const aie::vector<bf16, 32> q3 = aie::load_v<32>(st->att.q + 96);

  alignas(64) float s[L3_TOK];
  const bf16 *kp = kv;
#pragma clang loop unroll(disable)
  for (int t = 0; t < L3_TOK; t++) {
    aie::accum<accfloat, 32> acc = aie::mul(q0, aie::load_v<32>(kp));
    acc = aie::mac(acc, q1, aie::load_v<32>(kp + 32));
    acc = aie::mac(acc, q2, aie::load_v<32>(kp + 64));
    acc = aie::mac(acc, q3, aie::load_v<32>(kp + 96));
    s[t] = aie::reduce_add(acc.template to_vector<float>());
    kp += 256;
  }

  aie::vector<float, 32> sv = aie::mul(aie::load_v<32>(s), 0.0883883476f).template to_vector<float>();
  if (left < L3_TOK) {
    const auto valid = aie::lt(aie::load_v<32>(L3_IDX32), aie::broadcast<float, 32>((float)left));
    sv = aie::select(aie::broadcast<float, 32>(-1.0e30f), sv, valid);
  }
  const float bmax = aie::reduce_max(sv);
  const float old_m = st->att.m;
  const float m_new = old_m > bmax ? old_m : bmax;
  st->att.m = m_new;

  const float d = lfm3_exp32(aie::broadcast<float, 32>(scalar_fma(-1.0f, m_new, old_m))).get(0);
  aie::accum<accfloat, 32> pe;
  pe.from_vector(lfm3_exp32(aie::sub(sv, aie::broadcast<float, 32>(m_new))));
  const aie::vector<bf16, 32> pb = pe.template to_vector<bf16>();
  alignas(64) bf16 pb_arr[L3_TOK];
  aie::store_v(pb_arr, pb);

  aie::accum<accfloat, 32> pbf;
  pbf.from_vector(pb);
  const float psum = aie::reduce_add(pbf.template to_vector<float>());
  st->att.l = scalar_fma(st->att.l, d, psum);

  aie::accum<accfloat, 32> o0(aie::mul(aie::load_v<32>(st->att.o + 0), d));
  aie::accum<accfloat, 32> o1(aie::mul(aie::load_v<32>(st->att.o + 32), d));
  aie::accum<accfloat, 32> o2(aie::mul(aie::load_v<32>(st->att.o + 64), d));
  aie::accum<accfloat, 32> o3(aie::mul(aie::load_v<32>(st->att.o + 96), d));

  const bf16 *vp = kv + L3_D;
#pragma clang loop unroll(disable)
  for (int t = 0; t < left; t++) {
    const bf16 pt = pb_arr[t];
    o0 = aie::mac(o0, aie::load_v<32>(vp + 0), pt);
    o1 = aie::mac(o1, aie::load_v<32>(vp + 32), pt);
    o2 = aie::mac(o2, aie::load_v<32>(vp + 64), pt);
    o3 = aie::mac(o3, aie::load_v<32>(vp + 96), pt);
    vp += 256;
  }
  aie::store_v(st->att.o + 0, o0.template to_vector<float>());
  aie::store_v(st->att.o + 32, o1.template to_vector<float>());
  aie::store_v(st->att.o + 64, o2.template to_vector<float>());
  aie::store_v(st->att.o + 96, o3.template to_vector<float>());
}
#else
L3_COLD_FN void lfm3_attend_begin_r(const bf16 *x, lfm3_state *st, const int32_t *cnt) {
  const int core = cnt[7];
  // x: q[R*512], kcur[R*128], vcur[R*128], wqn[128], wkn[128], ang[R*128]
  const bf16 *qg = x;
  const bf16 *kcur = qg + L3_ROWS * 512;
  const bf16 *vcur = kcur + L3_ROWS * L3_D;
  const bf16 *wqn = vcur + L3_ROWS * L3_D;
  const bf16 *wkn = wqn + L3_D;
  const bf16 *ang = wkn + L3_D;

#pragma clang loop unroll(disable)
  for (int r = 0; r < L3_ROWS; r++) {
    lfm3_norm_rope_head(qg + r * 512 + core * L3_D, wqn, ang + r * L3_D, st->att.q[r]);
    lfm3_norm_rope_head(kcur + r * L3_D, wkn, ang + r * L3_D, st->att.kcur[r]);
#pragma clang loop unroll(disable)
    for (int i = 0; i < L3_D; i += 32)
      aie::store_v(st->att.vcur[r] + i, aie::load_v<32>(vcur + r * L3_D + i));
  }

#pragma clang loop unroll(disable)
  for (int r = 0; r < L3_ROWS; r++) {
    alignas(64) float sc[32];
#pragma clang loop unroll(disable)
    for (int j = 0; j < 32; j++)
      sc[j] = -1.0e30f;
#pragma clang loop unroll(disable)
    for (int j = 0; j <= r; j++) {
      aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(disable)
      for (int i = 0; i < L3_D; i += 32)
        acc = aie::mac(acc, aie::load_v<32>(st->att.q[r] + i), aie::load_v<32>(st->att.kcur[j] + i));
      sc[j] = scalar_mul(aie::reduce_add(acc.template to_vector<float>()), 0.0883883476f);
    }
    const aie::vector<float, 32> sv = aie::load_v<32>(sc);
    const float m = aie::reduce_max(sv);
    aie::accum<accfloat, 32> pe;
    pe.from_vector(lfm3_exp32(aie::sub(sv, aie::broadcast<float, 32>(m))));
    const aie::vector<bf16, 32> pb = pe.template to_vector<bf16>();
    alignas(64) bf16 pb_arr[32];
    aie::store_v(pb_arr, pb);
    aie::accum<accfloat, 32> pbf;
    pbf.from_vector(pb);
    st->att.m[r] = m;
    st->att.l[r] = aie::reduce_add(pbf.template to_vector<float>());
#pragma clang loop unroll(disable)
    for (int i = 0; i < L3_D; i += 32)
      aie::store_v(st->att.o[r] + i, aie::zeros<float, 32>());
#pragma clang loop unroll(disable)
    for (int j = 0; j <= r; j++) {
      const bf16 pj = pb_arr[j];
#pragma clang loop unroll(disable)
      for (int i = 0; i < L3_D; i += 32) {
        aie::accum<accfloat, 32> oa(aie::load_v<32>(st->att.o[r] + i));
        oa = aie::mac(oa, aie::load_v<32>(st->att.vcur[j] + i), pj);
        aie::store_v(st->att.o[r] + i, oa.template to_vector<float>());
      }
    }
  }
}

L3_COLD_FN void lfm3_attend_block_r(const bf16 *kv, lfm3_state *st, int left) {
  if (left <= 0)
    return;
  if (left > L3_TOK)
    left = L3_TOK;

  alignas(64) float s[L3_ROWS][L3_TOK];
  const bf16 *kp = kv;
#pragma clang loop unroll(disable)
  for (int t = 0; t < L3_TOK; t++) {
    const aie::vector<bf16, 32> k0 = aie::load_v<32>(kp + 0);
    const aie::vector<bf16, 32> k1 = aie::load_v<32>(kp + 32);
    const aie::vector<bf16, 32> k2 = aie::load_v<32>(kp + 64);
    const aie::vector<bf16, 32> k3 = aie::load_v<32>(kp + 96);
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++) {
      aie::accum<accfloat, 32> acc = aie::mul(aie::load_v<32>(st->att.q[r] + 0), k0);
      acc = aie::mac(acc, aie::load_v<32>(st->att.q[r] + 32), k1);
      acc = aie::mac(acc, aie::load_v<32>(st->att.q[r] + 64), k2);
      acc = aie::mac(acc, aie::load_v<32>(st->att.q[r] + 96), k3);
      s[r][t] = aie::reduce_add(acc.template to_vector<float>());
    }
    kp += 256;
  }

  alignas(64) bf16 pb_arr[L3_ROWS][L3_TOK];
#pragma clang loop unroll(disable)
  for (int r = 0; r < L3_ROWS; r++) {
    aie::vector<float, 32> sv = aie::mul(aie::load_v<32>(s[r]), 0.0883883476f).template to_vector<float>();
    if (left < L3_TOK) {
      const auto valid = aie::lt(aie::load_v<32>(L3_IDX32), aie::broadcast<float, 32>((float)left));
      sv = aie::select(aie::broadcast<float, 32>(-1.0e30f), sv, valid);
    }
    const float bmax = aie::reduce_max(sv);
    const float old_m = st->att.m[r];
    const float m_new = old_m > bmax ? old_m : bmax;
    st->att.m[r] = m_new;
    const float d = lfm3_exp32(aie::broadcast<float, 32>(scalar_fma(-1.0f, m_new, old_m))).get(0);
    aie::accum<accfloat, 32> pe;
    pe.from_vector(lfm3_exp32(aie::sub(sv, aie::broadcast<float, 32>(m_new))));
    const aie::vector<bf16, 32> pb = pe.template to_vector<bf16>();
    aie::store_v(pb_arr[r], pb);
    aie::accum<accfloat, 32> pbf;
    pbf.from_vector(pb);
    st->att.l[r] = scalar_fma(st->att.l[r], d, aie::reduce_add(pbf.template to_vector<float>()));
    for (int i = 0; i < L3_D; i += 32)
      aie::store_v(st->att.o[r] + i, aie::mul(aie::load_v<32>(st->att.o[r] + i), d).template to_vector<float>());
  }

  const bf16 *vp = kv + L3_D;
#pragma clang loop unroll(disable)
  for (int t = 0; t < left; t++) {
    const aie::vector<bf16, 32> v0 = aie::load_v<32>(vp + 0);
    const aie::vector<bf16, 32> v1 = aie::load_v<32>(vp + 32);
    const aie::vector<bf16, 32> v2 = aie::load_v<32>(vp + 64);
    const aie::vector<bf16, 32> v3 = aie::load_v<32>(vp + 96);
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++) {
      const bf16 pt = pb_arr[r][t];
      aie::accum<accfloat, 32> o0(aie::load_v<32>(st->att.o[r] + 0));
      aie::accum<accfloat, 32> o1(aie::load_v<32>(st->att.o[r] + 32));
      aie::accum<accfloat, 32> o2(aie::load_v<32>(st->att.o[r] + 64));
      aie::accum<accfloat, 32> o3(aie::load_v<32>(st->att.o[r] + 96));
      o0 = aie::mac(o0, v0, pt);
      o1 = aie::mac(o1, v1, pt);
      o2 = aie::mac(o2, v2, pt);
      o3 = aie::mac(o3, v3, pt);
      aie::store_v(st->att.o[r] + 0, o0.template to_vector<float>());
      aie::store_v(st->att.o[r] + 32, o1.template to_vector<float>());
      aie::store_v(st->att.o[r] + 64, o2.template to_vector<float>());
      aie::store_v(st->att.o[r] + 96, o3.template to_vector<float>());
    }
    vp += 256;
  }
}
#endif
#endif

} // namespace

extern "C" {

// cnt layout:
//  [0] kind (1..8)
//  [1] out-blocks (in main block loop)
//  [2] w-blocks per out-block
//  [3] emit rounds per out-block
//  [4] xblock iterations after first x
//  [5] tail emit rounds
//  [6] col (0..7), [7] core (0..3) [static buffer]
//  [8] active (0 or 1)
//  [9] flags (bit 0 = embed_only on K_IN; bit 1 = sliding on K_ATT)
// [10] nprev (past tokens in K_ATT)
// [11] peer exchange iterations (1 for K_GLU, K_DOWN; 0 otherwise)
// [12] pre_x packets before begin (0 for L3_ROWS==1)
// [13] chunk index for K_DOWN (0..2 when L3_ROWS>1)
L3_COLD void LFM3_SYM(lfm3_plan)(int32_t *cnt, int32_t ph, int32_t kinds, int32_t ntok, int32_t nslide, int32_t ph_flags) {
  const int kind = (kinds >> (4 * ph)) & 0xf;
  const int col = cnt[6];
  const int core = cnt[7];
  const int embed_only = ph_flags & 1;
  const int sliding = (ph_flags >> 1) & 1;
  (void)core;
  cnt[0] = kind;
  cnt[8] = 1;
  cnt[9] = ph_flags;
  cnt[11] = 0;
  cnt[12] = 0;
  cnt[13] = 0;
  if (kind == K_IN) {
    cnt[1] = 6;
    cnt[2] = 13;
    cnt[3] = 2 * L3_ROWS;
    cnt[4] = 0;
    cnt[5] = 4 * L3_ROWS;
    if (L3_ROWS > 1 && !embed_only)
      cnt[12] = 1;
  } else if (kind == K_CONV) {
    cnt[1] = 0;
    cnt[2] = 0;
    cnt[3] = 0;
    cnt[4] = 4; // taps0..3, taps3..6, state0..3, state2..5
    cnt[5] = (4 + 24) * L3_ROWS;
    if (L3_ROWS > 1)
      cnt[12] = L3_ROWS - 1;
  } else if (kind == K_OUT) {
    cnt[1] = 2;
    cnt[2] = 13;
    cnt[3] = 2 * L3_ROWS;
    cnt[4] = 0;
    cnt[5] = 0;
  } else if (kind == K_QKV) {
    cnt[1] = 3;
    cnt[2] = 13;
    cnt[3] = 2 * L3_ROWS;
    cnt[4] = 0;
    cnt[5] = 8 * L3_ROWS;
    if (L3_ROWS > 1)
      cnt[12] = 1;
  } else if (kind == K_ATT) {
#ifdef LFM3_ATT
    const int active = (col & 1) == 0 ? 1 : 0;
    cnt[8] = active;
    cnt[1] = 1;
    cnt[2] = 1; // 1 gate_w packet on w
    cnt[3] = 4 * L3_ROWS;
    const int np = sliding ? (ntok < L3_WIN ? ntok : L3_WIN) : ntok;
    cnt[10] = np;
    cnt[4] = sliding ? (np > 0 ? (np - 1) / L3_TOK + 1 : 1) : ((np > 0 ? (np - 1) / 256 + 1 : 1) * 8);
    (void)nslide;
    cnt[5] = 8 * L3_ROWS;
    if (L3_ROWS > 1)
      cnt[12] = 1;
#else
    (void)col;
    (void)ntok;
    (void)nslide;
    cnt[8] = 0;
    cnt[1] = cnt[2] = cnt[3] = cnt[4] = cnt[5] = 0;
#endif
  } else if (kind == K_GLU) {
    cnt[1] = 30;
    cnt[2] = 4;
    cnt[3] = 0; // set per-o by lfm3_peer_rx (o & 1) * L3_ROWS
    cnt[4] = 0;
    cnt[5] = 4 * L3_ROWS;
    cnt[11] = 1;
    if (L3_ROWS > 1)
      cnt[12] = 1;
  } else if (kind == K_DOWN) {
    cnt[1] = 4;
    cnt[2] = (L3_ROWS > 1) ? 5 : 15;
    cnt[3] = (L3_ROWS > 1) ? 0 : 1;
    cnt[4] = 0;
    cnt[5] = 0;
    cnt[8] = (L3_ROWS > 1) ? 3 : 1;
    cnt[11] = (L3_ROWS > 1) ? 0 : 1;
  } else if (kind == K_H) {
    cnt[1] = L3_HOUTS;
    cnt[2] = 4; // 8 k-blocks split even (cores 0,1) and odd (cores 2,3)
    cnt[3] = 2 * L3_ROWS;
    cnt[4] = 0;
    cnt[5] = 0;
    if (L3_ROWS > 1)
      cnt[12] = 1;
  }
}

#if LFM3_ROWS == 1
L3_COLD void LFM3_SYM(lfm3_begin)(const bf16 *x, lfm3_state *st, int32_t *cnt) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const int k = cnt[0];
  if (k == K_IN) {
    lfm3_sandwich(x, st, cnt, (cnt[9] & 1) != 0, false);
  } else if (k == K_QKV) {
    lfm3_sandwich(x, st, cnt, false, true);
  } else if (k == K_GLU) {
    lfm3_sandwich(x, st, cnt, false, false);
    lfm3_group_sums(st->x, st->sums, L3_H);
  } else if (k == K_H) {
    lfm3_sandwich(x, st, cnt, false, false);
    lfm3_group_sums(st->x, st->sums, L3_H);
  } else if (k == K_OUT) {
    for (int i = 0; i < L3_H; i += 32)
      aie::store_v(st->x + i, aie::load_v<32>(x + i));
    aie::store_v(st->x + L3_H, aie::zeros<bf16, 32>());
  } else if (k == K_DOWN) {
    lfm3_group_sums(x, st->sums, L3_INTER);
  } else if (k == K_CONV) {
    const int off = (cnt[6] * 4 + cnt[7]) * L3_CONV_W;
    for (int i = 0; i < L3_CONV_W; i += 32) {
      aie::store_v(st->conv.b + i, aie::load_v<32>(x + off + i));
      aie::store_v(st->conv.c + i, aie::load_v<32>(x + L3_H + off + i));
      aie::store_v(st->conv.xv + i, aie::load_v<32>(x + 2 * L3_H + off + i));
    }
  }
#ifdef LFM3_ATT
  else if (k == K_ATT) {
    lfm3_attend_begin(x, st, cnt);
  }
#endif
}

void LFM3_SYM(lfm3_block)(const uint8_t *blk, const bf16 *x, lfm3_state *st, const int32_t *cnt, int32_t o,
                          int32_t kb) {
  (void)o;
  const int k = cnt[0];
  if (kb == 0 && (k != K_ATT))
    zero_256<float, L3_MT>(st->acc);
  if (k == K_IN || k == K_OUT || k == K_QKV) {
    const q8x_blk_t *q = reinterpret_cast<const q8x_blk_t *>(blk);
    lfm3_acc_q8(q, st->x + kb * L3_QKT, st->acc);
  } else if (k == K_GLU || k == K_DOWN || k == K_H) {
    const q4nx_blk_t *q = reinterpret_cast<const q4nx_blk_t *>(blk);
    const int real_kb = 2 * kb + (cnt[7] >= 2 ? 1 : 0);
    const bf16 *B = (k == K_DOWN) ? x : st->x;
    lfm3_acc_q4(q, B + real_kb * L3_KT, st->sums + real_kb * (L3_KT / 32), st->acc);
  }
#ifdef LFM3_ATT
  else if (k == K_ATT) {
    const bf16 *gw = reinterpret_cast<const bf16 *>(blk);
    aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
    for (int i = 0; i < L3_H; i += 32)
      acc = aie::mac(acc, aie::load_v<32>(gw + i), aie::load_v<32>(st->x + i));
    const float gdot = bf16(aie::reduce_add(acc.template to_vector<float>()));
    const aie::vector<float, 32> e = lfm3_exp32(aie::broadcast<float, 32>(-gdot));
    const aie::vector<float, 16> denom = aie::add(aie::accum<accfloat, 16>(e.template extract<16>(0)), aie::accum<accfloat, 16>(aie::broadcast<float, 16>(1.0f))).template to_vector<float>();
    const float s = aie::inv(denom).get(0);
    st->att.gate = float(bf16(s));
  }
#endif
}

L3_COLD void LFM3_SYM(lfm3_peer_tx)(const lfm3_state *st, const int32_t *cnt, int32_t o, float *ptx) {
  (void)cnt;
  (void)o;
  aie::store_v(ptx, aie::load_v<16>(st->acc));
  aie::store_v(ptx + 16, aie::load_v<16>(st->acc + 16));
}

L3_COLD void LFM3_SYM(lfm3_peer_rx)(lfm3_state *st, int32_t *cnt, int32_t o, const float *prx) {
  const int odd_core = (cnt[7] >= 2) ? 1 : 0;
  if (cnt[0] == K_DOWN) {
    const int half = odd_core ? 16 : 0;
    const aie::vector<float, 16> sum =
        aie::add(aie::accum<accfloat, 16>(aie::load_v<16>(st->acc + half)),
                 aie::accum<accfloat, 16>(aie::load_v<16>(prx + half)))
            .template to_vector<float>();
    aie::store_v(st->acc, sum);
  } else {
    if ((o & 1) == odd_core) {
      const aie::vector<float, 16> gv =
          aie::add(aie::accum<accfloat, 16>(aie::load_v<16>(st->acc)),
                   aie::accum<accfloat, 16>(aie::load_v<16>(prx)))
              .template to_vector<float>();
      const aie::vector<float, 16> uv =
          aie::add(aie::accum<accfloat, 16>(aie::load_v<16>(st->acc + 16)),
                   aie::accum<accfloat, 16>(aie::load_v<16>(prx + 16)))
              .template to_vector<float>();
      alignas(64) float out[16];
      const aie::accum<accfloat, 16> ea(lfm3_exp16(aie::mul(gv, -1.0f).template to_vector<float>()));
      const aie::vector<float, 16> d =
          aie::add(ea, aie::accum<accfloat, 16>(aie::broadcast<float, 16>(1.0f))).template to_vector<float>();
      const aie::vector<float, 16> s = aie::inv(d);
      const aie::vector<float, 16> si = aie::mul(gv, s).template to_vector<float>();
      aie::store_v(out, aie::mul(si, uv).template to_vector<float>());
      narrow_to_bf16<16>(st->glu_out, out);
    }
    cnt[3] = o & 1;
  }
}

L3_COLD void LFM3_SYM(lfm3_emit)(const lfm3_state *st, const bf16 *x, const int32_t *cnt, int32_t o, int32_t q, bf16 *y) {
  (void)x;
  (void)o;
  const int k = cnt[0];
  if (k == K_GLU) {
    aie::store_v(y, aie::load_v<16>(st->glu_out));
  }
#ifdef LFM3_ATT
  else if (k == K_ATT) {
    const int c = cnt[7];
    const bf16 *src = (q < 2) ? (st->att.kcur + c * 32 + q * 16) : (st->att.vcur + c * 32 + (q - 2) * 16);
    aie::store_v(y, aie::load_v<16>(src));
  }
#endif
  else {
    narrow_to_bf16<L3_PR>(y, st->acc + q * L3_PR);
  }
}

L3_COLD void LFM3_SYM(lfm3_xblock)(const bf16 *x, lfm3_state *st, const int32_t *cnt, int32_t b) {
  const int k = cnt[0];
  if (k == K_CONV) {
    lfm3_conv_step(x, st, cnt, b);
  }
#ifdef LFM3_ATT
  else if (k == K_ATT) {
    lfm3_attend_block(x, st, cnt[10] - b * L3_TOK);
  }
#endif
}

L3_COLD void LFM3_SYM(lfm3_tail)(const lfm3_state *st, const int32_t *cnt, int32_t q, bf16 *y) {
  const int k = cnt[0];
  if (k == K_CONV) {
    if (q < 4) {
      aie::store_v(y, aie::load_v<16>(st->conv.out + q * 16));
    } else {
      const int qq = q - 4;
      const int row = qq / 4;
      const int off = (qq % 4) * 16;
      aie::store_v(y, aie::load_v<16>(st->conv.hist[row] + off));
    }
  }
#ifdef LFM3_ATT
  else if (k == K_ATT) {
    const float inv_l = aie::inv(aie::broadcast<float, 16>(st->att.l)).get(0);
    const float sc = scalar_mul(st->att.gate, inv_l);
    const aie::vector<float, 16> ov = aie::mul(aie::load_v<16>(st->att.o + q * 16), sc).template to_vector<float>();
    aie::accum<accfloat, 16> oa;
    oa.from_vector(ov);
    aie::store_v(y, oa.template to_vector<bf16>());
  }
#endif
  else if (k == K_QKV && q >= 4) {
    aie::store_v(y, aie::load_v<16>(st->hn + (q - 4) * 16));
  } else {
    aie::store_v(y, aie::load_v<16>(st->res + q * 16));
  }
}
#else
L3_COLD void LFM3_SYM(lfm3_pre_x)(const bf16 *x, lfm3_state *st, const int32_t *cnt, int32_t idx) {
  const int k = cnt[0];
#if LFM3_CONV
  if (k == K_CONV) {
    const int off = (cnt[6] * 4 + cnt[7]) * L3_CONV_W;
    for (int i = 0; i < L3_CONV_W; i += 32) {
      aie::store_v(st->conv.b[idx] + i, aie::load_v<32>(x + off + i));
      aie::store_v(st->conv.c[idx] + i, aie::load_v<32>(x + L3_H + off + i));
      aie::store_v(st->conv.xv[idx] + i, aie::load_v<32>(x + 2 * L3_H + off + i));
    }
    return;
  }
#else
  (void)idx;
#endif
#ifdef LFM3_ATT
  if (k == K_ATT) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++)
      for (int i = 0; i < L3_H; i += 32)
        aie::store_v(st->x[r] + i, aie::load_v<32>(x + r * L3_H + i));
    return;
  }
#endif
#if !LFM3_ONLY_ATT
  lfm3_sandwich_pre(x, st);
#else
  (void)st;
  (void)x;
#endif
}

L3_COLD void LFM3_SYM(lfm3_begin)(const bf16 *x, lfm3_state *st, int32_t *cnt) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const int k = cnt[0];
#if !LFM3_ONLY_ATT
#if LFM3_CONV
  if (k == K_IN) {
    lfm3_sandwich_fin(x, st, cnt, (cnt[9] & 1) != 0, false);
  } else
#endif
  if (k == K_QKV) {
    lfm3_sandwich_fin(x, st, cnt, false, true);
  } else if (k == K_GLU
#if LFM3_HEAD
             || k == K_H
#endif
  ) {
    lfm3_sandwich_fin(x, st, cnt, false, false);
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++)
      lfm3_group_sums(st->x[r], st->sums[r], L3_H);
  } else if (k == K_OUT) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++) {
      for (int i = 0; i < L3_H; i += 32)
        aie::store_v(st->x[r] + i, aie::load_v<32>(x + r * L3_H + i));
      aie::store_v(st->x[r] + L3_H, aie::zeros<bf16, 32>());
    }
  } else if (k == K_DOWN) {
    const int chunk = cnt[13]++;
    if (chunk == 0) {
#pragma clang loop unroll(disable)
      for (int o = 0; o < 4; o++)
        for (int r = 0; r < L3_ROWS; r++)
          zero_256<float, L3_MT>(st->acc[o][r]);
    }
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++)
      lfm3_group_sums(x + r * (10 * L3_KT), st->sums[r] + chunk * 80, 10 * L3_KT);
    if (chunk == 2) {
      cnt[11] = 1;
      cnt[3] = L3_ROWS;
    } else {
      cnt[11] = 0;
      cnt[3] = 0;
    }
  }
#if LFM3_CONV
  else if (k == K_CONV) {
    const int off = (cnt[6] * 4 + cnt[7]) * L3_CONV_W;
    const int r = L3_ROWS - 1;
    for (int i = 0; i < L3_CONV_W; i += 32) {
      aie::store_v(st->conv.b[r] + i, aie::load_v<32>(x + off + i));
      aie::store_v(st->conv.c[r] + i, aie::load_v<32>(x + L3_H + off + i));
      aie::store_v(st->conv.xv[r] + i, aie::load_v<32>(x + 2 * L3_H + off + i));
    }
  }
#endif
#endif // !LFM3_ONLY_ATT
#ifdef LFM3_ATT
  if (k == K_ATT) {
    lfm3_attend_begin_r(x, st, cnt);
  }
#endif
}

void LFM3_SYM(lfm3_block)(const uint8_t *blk, const bf16 *x, lfm3_state *st, const int32_t *cnt, int32_t o,
                          int32_t kb) {
  const int k = cnt[0];
#if !LFM3_ONLY_ATT
  if (kb == 0 && (k != K_ATT) && (k != K_DOWN)) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++)
      zero_256<float, L3_MT>(st->acc[0][r]);
  }
#if LFM3_CONV
  if (k == K_IN) {
    const q8x_blk_t *q = reinterpret_cast<const q8x_blk_t *>(blk);
    lfm3_acc_q8_r(q, st->x[0] + kb * L3_QKT, 2112, st->acc[0][0], L3_MT);
  } else
#endif
  if (k == K_OUT || k == K_QKV) {
    const q8x_blk_t *q = reinterpret_cast<const q8x_blk_t *>(blk);
    lfm3_acc_q8_r(q, st->x[0] + kb * L3_QKT, 2112, st->acc[0][0], L3_MT);
  } else if (k == K_GLU
#if LFM3_HEAD
             || k == K_H
#endif
  ) {
    const q4nx_blk_t *q = reinterpret_cast<const q4nx_blk_t *>(blk);
    const int real_kb = 2 * kb + (cnt[7] >= 2 ? 1 : 0);
    lfm3_acc_q4_r(q, st->x[0] + real_kb * L3_KT, 2112, st->sums[0] + real_kb * (L3_KT / 32), 256, st->acc[0][0], L3_MT);
  } else if (k == K_DOWN) {
    const q4nx_blk_t *q = reinterpret_cast<const q4nx_blk_t *>(blk);
    const int chunk = cnt[13] - 1;
    const int real_kb = 2 * kb + (cnt[7] >= 2 ? 1 : 0);
    lfm3_acc_q4_r(q, x + real_kb * L3_KT, 10 * L3_KT, st->sums[0] + chunk * 80 + real_kb * (L3_KT / 32), 256,
                  st->acc[o][0], L3_MT);
  }
#else
  (void)x;
  (void)o;
  (void)kb;
#endif
#ifdef LFM3_ATT
  if (k == K_ATT) {
    const bf16 *gw = reinterpret_cast<const bf16 *>(blk);
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++) {
      aie::accum<accfloat, 32> acc = aie::zeros<accfloat, 32>();
      for (int i = 0; i < L3_H; i += 32)
        acc = aie::mac(acc, aie::load_v<32>(gw + i), aie::load_v<32>(st->x[r] + i));
      const float gdot = bf16(aie::reduce_add(acc.template to_vector<float>()));
      const aie::vector<float, 32> e = lfm3_exp32(aie::broadcast<float, 32>(-gdot));
      const aie::vector<float, 16> denom =
          aie::add(aie::accum<accfloat, 16>(e.template extract<16>(0)),
                   aie::accum<accfloat, 16>(aie::broadcast<float, 16>(1.0f)))
              .template to_vector<float>();
      st->att.gate[r] = float(bf16(aie::inv(denom).get(0)));
    }
  }
#endif
}

L3_COLD void LFM3_SYM(lfm3_peer_tx)(const lfm3_state *st, const int32_t *cnt, int32_t o, float *ptx) {
#if !LFM3_ONLY_ATT
  const int ao = (cnt[0] == K_DOWN) ? o : 0;
#pragma clang loop unroll(disable)
  for (int r = 0; r < L3_ROWS; r++) {
    aie::store_v(ptx + r * L3_MT, aie::load_v<16>(st->acc[ao][r]));
    aie::store_v(ptx + r * L3_MT + 16, aie::load_v<16>(st->acc[ao][r] + 16));
  }
#else
  (void)st; (void)cnt; (void)o; (void)ptx;
#endif
}

L3_COLD void LFM3_SYM(lfm3_peer_rx)(lfm3_state *st, int32_t *cnt, int32_t o, const float *prx) {
#if !LFM3_ONLY_ATT
  const int odd_core = (cnt[7] >= 2) ? 1 : 0;
  if (cnt[0] == K_DOWN) {
    const int half = odd_core ? 16 : 0;
#pragma clang loop unroll(disable)
    for (int r = 0; r < L3_ROWS; r++) {
      const aie::vector<float, 16> sum =
          aie::add(aie::accum<accfloat, 16>(aie::load_v<16>(st->acc[o][r] + half)),
                   aie::accum<accfloat, 16>(aie::load_v<16>(prx + r * L3_MT + half)))
              .template to_vector<float>();
      aie::store_v(st->acc[o][r], sum);
    }
  } else {
    if ((o & 1) == odd_core) {
#pragma clang loop unroll(disable)
      for (int r = 0; r < L3_ROWS; r++) {
        const aie::vector<float, 16> gv =
            aie::add(aie::accum<accfloat, 16>(aie::load_v<16>(st->acc[0][r])),
                     aie::accum<accfloat, 16>(aie::load_v<16>(prx + r * L3_MT)))
                .template to_vector<float>();
        const aie::vector<float, 16> uv =
            aie::add(aie::accum<accfloat, 16>(aie::load_v<16>(st->acc[0][r] + 16)),
                     aie::accum<accfloat, 16>(aie::load_v<16>(prx + r * L3_MT + 16)))
                .template to_vector<float>();
        alignas(64) float out[16];
        const aie::accum<accfloat, 16> ea(lfm3_exp16(aie::mul(gv, -1.0f).template to_vector<float>()));
        const aie::vector<float, 16> d =
            aie::add(ea, aie::accum<accfloat, 16>(aie::broadcast<float, 16>(1.0f))).template to_vector<float>();
        const aie::vector<float, 16> s = aie::inv(d);
        const aie::vector<float, 16> si = aie::mul(gv, s).template to_vector<float>();
        aie::store_v(out, aie::mul(si, uv).template to_vector<float>());
        narrow_to_bf16<16>(st->glu_out[r], out);
      }
    }
    cnt[3] = (o & 1) ? L3_ROWS : 0;
  }
#else
  (void)st; (void)cnt; (void)o; (void)prx;
#endif
}

L3_COLD void LFM3_SYM(lfm3_emit)(const lfm3_state *st, const bf16 *x, const int32_t *cnt, int32_t o, int32_t q, bf16 *y) {
  (void)x;
  const int k = cnt[0];
#if !LFM3_ONLY_ATT
  if (k == K_GLU) {
    aie::store_v(y, aie::load_v<16>(st->glu_out[q]));
    return;
  } else if (k == K_DOWN) {
    narrow_to_bf16<L3_PR>(y, st->acc[o][q]);
    return;
  }
#else
  (void)o;
#endif
#ifdef LFM3_ATT
  if (k == K_ATT) {
    const int c = cnt[7];
    const int r = q / 4;
    const int qq = q % 4;
    const bf16 *src = (qq < 2) ? (st->att.kcur[r] + c * 32 + qq * 16) : (st->att.vcur[r] + c * 32 + (qq - 2) * 16);
    aie::store_v(y, aie::load_v<16>(src));
    return;
  }
#endif
#if !LFM3_ONLY_ATT
  const int r = q / 2;
  const int qq = q % 2;
  narrow_to_bf16<L3_PR>(y, st->acc[0][r] + qq * L3_PR);
#else
  (void)q; (void)y;
#endif
}

L3_COLD void LFM3_SYM(lfm3_xblock)(const bf16 *x, lfm3_state *st, const int32_t *cnt, int32_t b) {
  const int k = cnt[0];
#if LFM3_CONV
  if (k == K_CONV) {
    lfm3_conv_step_r(x, st, cnt, b);
  }
#else
  (void)b;
#endif
#ifdef LFM3_ATT
  if (k == K_ATT) {
    lfm3_attend_block_r(x, st, cnt[10] - b * L3_TOK);
  }
#endif
}

L3_COLD void LFM3_SYM(lfm3_tail)(const lfm3_state *st, const int32_t *cnt, int32_t q, bf16 *y) {
  const int k = cnt[0];
#if LFM3_CONV
  if (k == K_CONV) {
    if (q < 4 * L3_ROWS) {
      const int r = q / 4;
      const int off = (q % 4) * 16;
      aie::store_v(y, aie::load_v<16>(st->conv.out[r] + off));
    } else if (q < 4 * L3_ROWS + (L3_ROWS - 1) * 24) {
      const int qq = q - 4 * L3_ROWS;
      const int r = qq / 24;
      const int rem = qq % 24;
      const int row = rem / 4;
      const int off = (rem % 4) * 16;
      aie::store_v(y, aie::load_v<16>(st->conv.hist_r[r][row] + off));
    } else {
      const int qq = q - 4 * L3_ROWS - (L3_ROWS - 1) * 24;
      const int row = qq / 4;
      const int off = (qq % 4) * 16;
      aie::store_v(y, aie::load_v<16>(st->conv.hist[row] + off));
    }
    return;
  }
#endif
#ifdef LFM3_ATT
  if (k == K_ATT) {
    const int r = q / 8;
    const int qq = q % 8;
    const float inv_l = aie::inv(aie::broadcast<float, 16>(st->att.l[r])).get(0);
    const float sc = scalar_mul(st->att.gate[r], inv_l);
    const aie::vector<float, 16> ov = aie::mul(aie::load_v<16>(st->att.o[r] + qq * 16), sc).template to_vector<float>();
    aie::accum<accfloat, 16> oa;
    oa.from_vector(ov);
    aie::store_v(y, oa.template to_vector<bf16>());
    return;
  }
#endif
#if !LFM3_ONLY_ATT
  if (k == K_QKV && q >= 4 * L3_ROWS) {
    const int qq = q - 4 * L3_ROWS;
    const int r = qq / 4;
    const int off = (qq % 4) * 16;
    aie::store_v(y, aie::load_v<16>(st->hn[r] + off));
  } else {
    const int r = q / 4;
    const int off = (q % 4) * 16;
    aie::store_v(y, aie::load_v<16>(st->res[r] + off));
  }
#else
  (void)k; (void)q; (void)y;
#endif
}
#endif

} // extern "C"
