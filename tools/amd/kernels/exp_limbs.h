//===- exp_limbs.h - e^d of 32 floats on bf16 limbs -----------------*- C++ -*-===//
//
// gptoss_layer.cc's and lfm3_layer.cc's exponential. Included after utils.h.
//===----------------------------------------------------------------------===//
#pragma once

// e^d of 32 values (outside -80 .. 80 as the end): 2^k p(f) with t = d log2(e) = k + f, |f| <=
// 1/2 (aie_kernels' exp2_bf16.h's exp2_f32_32: the 1.5 * 2^23 rounding, a quartic by Horner's
// rule on f's and p's two bf16 limbs, within 3e-6 of 2^f, k added into the exponent field). t
// is from d's two limbs and log2(e)'s (their three larger products: 1e-5 of t, so e^d within
// 1e-4 for |d| below 10). exp_f32 (exact in float32, on three limbs, 16 values a call) took 7 of
// the 10 us an object of the attention computed: 33 calls. noinline: one copy in a core's program
// for all its callers (gptoss_layer.cc's softmax, glu and routing; lfm3_layer.cc's glu, gate and
// softmax).
__attribute__((noinline)) static aie::vector<float, 32> exp_limbs32(aie::vector<float, 32> d) {
  using acc_t = aie::accum<accfloat, 32>;
  using bf_t = aie::vector<bf16, 32>;
  auto acc = [](float c) { return acc_t(aie::broadcast<float, 32>(c)); };
  const acc_t da(aie::min(aie::max(d, aie::broadcast<float, 32>(-80.0f)), aie::broadcast<float, 32>(80.0f)));
  const bf_t hi = da.template to_vector<bf16>();
  const bf_t lo = aie::msc(da, hi, bf16(1.0f)).template to_vector<bf16>();
  // log2(e) = 1.4375 + 0.00519504 (the first exact in bf16), smallest product first
  acc_t t = aie::mul(lo, bf16(1.4375f));
  t = aie::mac(t, hi, bf16(0.00519504f));
  t = aie::mac(t, hi, bf16(1.4375f));
  const aie::vector<float, 32> magic = aie::broadcast<float, 32>(12582912.0f);
  const aie::vector<float, 32> tm = aie::add(t.template to_vector<float>(), magic);
  const bf_t k = acc_t(aie::sub(tm, magic)).template to_vector<bf16>(); // an integer: exact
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
