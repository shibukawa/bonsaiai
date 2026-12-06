//===- sigmoid_silu.cc - the w whose silu is sigmoid(z) -----------*- C++ -*-===//
//
// Qwen4's Gated DeltaNet gates its norm by sigmoid(z) where Qwen3.5's gates it by silu(z). The decode
// step's GatedDeltaRule (gdn.cc's gdn_norm) computes silu of what it is given and has no program
// memory to spare for another activation (48 bytes), so it is given w with silu(w) = sigmoid(z):
// s = sigmoid(z) in (0, 1), and w the root of w sigmoid(w) = s above -1.28 (in [0, 1.28)), by Newton's
// method from 2 s, 3 steps (silu is convex there: from above it falls to the root). Float32 inside, w rounded
// once to bf16 (silu(w) then within about 2^-9 of s, bf16's precision). tools/amd/iron_hc.py.
//===----------------------------------------------------------------------===//
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/exp_f32.h"

namespace {
constexpr unsigned L = 16;
constexpr int STEPS = 3; // the error is bf16's from 3 on (silu(w) within 0.49 % of s)
using acc_t = aie::accum<accfloat, L>;
using fv_t = aie::vector<float, L>;

inline __attribute__((always_inline)) fv_t sigmoid(fv_t x) {
  const acc_t e = exp_f32<L>(acc_t(aie::mul(x, aie::broadcast<float, L>(-1.0f))));
  return aie::inv(aie::add(e, acc_t(aie::broadcast<float, L>(1.0f))).to_vector<float>());
}

inline __attribute__((always_inline)) fv_t mulf(fv_t a, fv_t b) { return aie::mul(a, b).to_vector<float>(); }
} // namespace

extern "C" {

void sigmoid_as_silu_bf16_size(bfloat16 *restrict input, bfloat16 *restrict output, int32_t vector_size) {
  event0();
  const auto saved_rounding = aie::get_rounding();
  aie::set_rounding(aie::rounding_mode::conv_even);
  const fv_t one = aie::broadcast<float, L>(1.0f);
  for (int i = 0; i < vector_size; i += (int)L) {
    const fv_t s = sigmoid(acc_t(aie::load_v<L>(input + i)).to_vector<float>());
    fv_t w = mulf(s, aie::broadcast<float, L>(2.0f));
    for (int k = 0; k < STEPS; k++) {
      const fv_t sw = sigmoid(w);
      const fv_t f = aie::sub(mulf(w, sw), s);                        // w sigmoid(w) - s
      const fv_t d = mulf(sw, aie::add(one, mulf(w, aie::sub(one, sw)))); // its derivative
      w = aie::sub(w, mulf(f, aie::inv(d)));
    }
    aie::store_v(output + i, acc_t(w).to_vector<bfloat16>());
  }
  aie::set_rounding(saved_rounding);
  event1();
}

} // extern "C"
