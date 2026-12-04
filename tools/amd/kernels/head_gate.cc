//===- head_gate.cc - GatedAttention per-head sigmoid gate -*- C++ -*-===//
//
// For each row of M: reads `o` (16 heads * 128 = 2048 bf16) and `g` (16 bf16
// gate logits), computes sg = 1 / (1 + exp(-g)) in float32, and writes
// out[h * 128 .. (h + 1) * 128] = bf16(o[h] * bf16(sg[h])) rounded conv_even.
//===----------------------------------------------------------------------===//
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/exp_f32.h"

constexpr int HG_HEADS = 16;
constexpr int HG_D = 128;

extern "C" {

void head_gate_bf16(const bfloat16 *restrict o, const bfloat16 *restrict g, bfloat16 *restrict out) {
  event0();
  const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  using acc16 = aie::accum<accfloat, 16>;
  using bf16x16 = aie::vector<bfloat16, 16>;
  using bf16x64 = aie::vector<bfloat16, 64>;

  const bf16x16 gv = aie::load_v<16>(g);
  const acc16 e = exp_f32<16>(acc16(aie::mul(gv, aie::broadcast<bfloat16, 16>(-1.0f))));
  const aie::vector<float, 16> denom = aie::add(e, acc16(aie::broadcast<float, 16>(1.0f))).to_vector<float>();
  const bf16x16 sg = acc16(aie::inv(denom)).to_vector<bfloat16>();

  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_RANGE(HG_HEADS, HG_HEADS)
  for (int h = 0; h < HG_HEADS; h++) {
    const bf16x64 sc = aie::broadcast<bfloat16, 64>(sg.get(h));
    aie::store_v(out + h * HG_D, aie::mul(aie::load_v<64>(o + h * HG_D), sc).to_vector<bfloat16>());
    aie::store_v(out + h * HG_D + 64, aie::mul(aie::load_v<64>(o + h * HG_D + 64), sc).to_vector<bfloat16>());
  }
  aie::set_rounding(saved);
  event1();
}

void sum_logit_parts_bf16(const bfloat16 *restrict in, bfloat16 *restrict out) {
  event0();
  const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  const aie::vector<bfloat16, 64> a = aie::load_v<64>(in);
  const aie::vector<bfloat16, 64> b = aie::load_v<64>(in + 64);
  const aie::vector<bfloat16, 64> one = aie::broadcast<bfloat16, 64>(1.0f);
  aie::store_v(out, aie::mac(aie::mul(a, one), b, one).to_vector<bfloat16>());
  aie::set_rounding(saved);
  event1();
}

} // extern "C"
