//===- q8x.h - the q8x block ------------------------------------------*- C++ -*-===//
//
// q8x (tools/amd/iron_gptoss_layer.py's q8x_table, also LFM3's projections: iron_lfm3_layer.py):
// 32 out-features by 160 in-features, a bf16 scale per 32 in-features of an out-feature
// ([group][out-feature]), int8 codes in strips of 16 out-features, each strip column-major
// ([strip][in-feature][16], as q8's), then the out-features' bias (the first k-block's; zero
// after). w = scale * code. 5504 bytes, an mx4 block's (gpt-oss puts both in one weight object).
// For gptoss_layer.cc, lfm3_layer.cc and q8x_dequant.cc.
//===----------------------------------------------------------------------===//
#pragma once

#include <stdint.h>

constexpr int Q8X_KT = 160; // in-features a block
constexpr int Q8X_MT = 32;  // out-features a block

struct q8x_blk_t {
  bf16 scales[Q8X_KT / 32 * Q8X_MT]; // [group][out-feature]
  int8_t qs[Q8X_MT * Q8X_KT];        // [strip of 16 out-features][in-feature][16]
  bf16 bias[Q8X_MT];                 // the first k-block's
};
static_assert(sizeof(q8x_blk_t) == 5504, "q8x block bytes");
