//===- mx4.h - mx4 blocks: the layout, the scales, the codes ---------*- C++ -*-===//
//
// moe_mx4.cc's block (the layout in its header) and its decoding, for moe_mx4.cc and
// moe_mx4_rows.cc (and gptoss_layer.cc through moe_mx4.cc). Included after utils.h and the
// constants KT (a block's in-features), MT (its out-features, 32) and PR (a strip's, 16).
//===----------------------------------------------------------------------===//
#pragma once

struct mx4_blk_t {
  uint8_t exps[MT * KT / 32]; // each group's MXFP4 exponent (exp_scales)
  uint8_t codes[MT * KT / 2];
  bf16 bias[MT];
};

// A group's scale 2^(E - 128) from its MXFP4 exponent byte E (the block's exps): bf16's exponent
// field E - 1, no mantissa. 16 at a time (a strip's out-features of a group).
static inline aie::vector<bf16, 16> exp_scales(const uint8_t *p) {
  aie::vector<uint8_t, 16> e = aie::load_v<16>(p);
  aie::vector<uint16_t, 16> w = aie::unpack(e);
  w = aie::upshift(aie::sub(w, uint16_t(1)), 7);
  return aie::vector_cast<bf16>(w);
}

// The 128 codes of unit u (8 in-features of a strip's 16 out-features) as v, -12..12.
static inline aie::vector<int8_t, 8 * PR> mx4_codes(const mx4_blk_t *A, int u) {
  aie::vector<uint4, 8 * PR> c4 =
      aie::load_v<8 * PR>(reinterpret_cast<const uint4 *>(A->codes + u * 4 * PR));
  aie::vector<uint8_t, 8 * PR> c = aie::unpack(c4);
  aie::vector<int8_t, 8 * PR> m = aie::vector_cast<int8_t>(aie::bit_and(uint8_t(7), c));
  aie::vector<int8_t, 8 * PR> m2 = aie::sub(aie::upshift(m, 1), int8_t(4));
  aie::vector<int8_t, 8 * PR> m4 = aie::sub(aie::upshift(m, 2), int8_t(16));
  aie::vector<int8_t, 8 * PR> v = aie::max(m, aie::max(m2, m4));
  aie::mask<8 * PR> neg = aie::ge(c, uint8_t(8));
  return aie::select(v, aie::neg(v), neg);
}
