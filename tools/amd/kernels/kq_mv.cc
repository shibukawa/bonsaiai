//===- kq_mv.cc - y = W x for 2- and 3-bit K-quant weights -------*- C++ -*-===//
//
// q2k and q3k (tools/amd/iron_lowbit.py): llama.cpp's K quants, laid out for the NPU as q4nx is: a
// block of 32 out-features by 256 in-features, each out-feature's 256 a super block with a bf16
// scale d, each 16 of them a sub block with a 4-bit k, each value an odd level (2 q - (2^bits - 1))
// times d k. A block: d [m] (32 bf16), k [g][m] (16 x 32 nibbles, m even in the low one), then the
// codes in strips of 16 out-features, 8 in-features of a strip a unit ([k][m], 128 codes): their
// low 2 bits 32 bytes a unit (byte j: codes j, j + 32, j + 64, j + 96 in bits 0-1, 2-3, 4-5, 6-7),
// then (3 bits) their high bits 16 bytes a unit (bit p of the 128: code p's). 2368 and 3392 bytes
// a block (2.31 and 3.31 bits a weight). The blocks come in q4nx's order.
//
// KQ_K is the in-features, a multiple of 256; Q_OUT the out-features a core keeps (64 or 32).
//===----------------------------------------------------------------------===//

#include "kq.h"

#ifndef KQ_K
#error "kq_mv.cc needs -DKQ_K"
#endif
#ifndef Q_OUT
#define Q_OUT 64
#endif

constexpr int K = KQ_K;
constexpr int OUT = Q_OUT;
constexpr int KT = kq::KT;
constexpr int MT = kq::MT;
static_assert(K % 256 == 0, "K must be a multiple of 256");
static_assert(OUT == 32 || OUT == 64, "a core keeps one or two halves");
using kq::kq_accumulate;
using kq::kq_block;

#if KQ_BITS == 2
#define KQ(name) q2k_##name
#else
#define KQ(name) q3k_##name
#endif

extern "C" {

// The GEMV's calls (q4_mv.cc's; no minima, so no sums).
void KQ(mv_begin)(const bf16 *x, bf16 *sums, float *acc) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  (void)x;
  (void)sums;
  zero_256<float, OUT>(acc);
}

void KQ(mv_block)(const uint8_t *block, const bf16 *x, const bf16 *sums, float *acc, int32_t kb,
                  int32_t h) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  (void)sums;
  kq_accumulate(reinterpret_cast<const kq_block *>(block), x + KT * kb, acc + MT * h);
}

void KQ(mv_end)(float *acc, bf16 *y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  narrow_to_bf16<OUT>(y, acc);
  zero_256<float, OUT>(acc);
}

} // extern "C"
