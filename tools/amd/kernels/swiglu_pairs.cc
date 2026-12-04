//===- swiglu_pairs.cc - SwiGLU on interleaved [gate_16, up_16] -*- C++ -*-===//
//
// Each 32-element block holds 16 gate values followed by 16 up values.
// Computes silu(gate) * up in float32 (exp_f32 + reciprocal) and stores
// 16 bf16 values rounded conv_even.
//===----------------------------------------------------------------------===//
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/exp_f32.h"
#include "common/f32_split.h"

extern "C" {

void swiglu_pairs_bf16(const bfloat16 *restrict in, bfloat16 *restrict out, int32_t pairs) {
  event0();
  const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  using acc16 = aie::accum<accfloat, 16>;
  using bf16x16 = aie::vector<bfloat16, 16>;

  AIE_PREPARE_FOR_PIPELINING
  for (int i = 0; i < pairs; i++) {
    const bf16x16 g = aie::load_v<16>(in);
    const bf16x16 u = aie::load_v<16>(in + 16);
    in += 32;
    const acc16 e = exp_f32<16>(acc16(aie::mul(g, aie::broadcast<bfloat16, 16>(-1.0f))));
    const aie::vector<float, 16> denom = aie::add(e, acc16(aie::broadcast<float, 16>(1.0f))).to_vector<float>();
    const acc16 q(aie::inv(denom));
    const bf16x16 s = mul_limbs(bf16_limbs(q), g).to_vector<bfloat16>();
    aie::store_v(out, aie::mul(s, u).to_vector<bfloat16>());
    out += 16;
  }
  aie::set_rounding(saved);
  event1();
}

} // extern "C"
