//===- mv_rows.h - the GEMV of q8 and q6: one row and a few -----*- C++ -*-===//
//
// y = W x for ROWS rows of x at once (a call checking drafts: the next token
// and the drafts after it). A block's codes are expanded to bf16 once and
// multiply every row; each row's sums and roundings are those of the one-row
// GEMV (accumulate_one, below) on it alone.
//
// Included by q8_mv.cc and q6_mv.cc after their block, their codes(A, u),
// the 128 codes of unit u (8 in-features of a strip's 16 out-features, the
// units in the order the one-row GEMV reads them), and their cursor
// (accumulate_one's). x comes 256 in-features of every row at a time (the
// rows KT apart), a core's accumulators 64 floats a row (ROWS * 64), y's
// rows OUT apart.
//===----------------------------------------------------------------------===//

#ifndef Q_ROWS
#define Q_ROWS 1
#endif
constexpr int ROWS = Q_ROWS;
constexpr int ACC_ROW = 2 * MT;

// c[0:MT] += dequantize(A) * B[0:KT], as q4nx_accumulate without the minima: each 32 in-features'
// codes times B summed (exact in the accumulator: a code of 8 bits or less is exact in bf16), times
// the scales. The GEMV of one row. next is the format's cursor over A's codes (Cursor(A)), read in
// the units' order: next(sv) the 128 codes of unit sv of the 4 at hand, next.step() after them.
// (Each format's cursor keeps the loop the format's GEMV had: q8 advances a pointer every unit,
// q6 an index every 4. Peano makes the same code of them as before they were shared.)
template <typename Cursor, typename Block>
static inline void accumulate_one(const Block *A, const bf16 *B, float *c) {
  Cursor next(A);
  AIE_LOOP_RANGE(MT / PR, MT / PR)
  for (int row = 0; row < MT; row += PR) {
    aie::accum<accfloat, PR> c_accum;
    c_accum.from_vector(aie::load_v<PR>(c + row));
    const bf16 *it_B = B;
    uint32_t scale_offset = row;
    AIE_LOOP_RANGE(KT / 32, KT / 32)
    for (int sub = 0; sub < KT / 32; sub++) {
      aie::vector<bf16, 32> b_col = aie::load_v<32>(it_B);
      it_B += 32;
      aie::vector<bf16, PR> a_scales = aie::load_v<PR>(A->scales + scale_offset);
      scale_offset += MT;
      aie::vector<bf16, PR * 8> a_bf16[4];
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
        aie::vector<int8_t, PR * 8> a = next(sv);
        aie::accum<accfloat, PR * 8> acc;
        acc.from_vector(aie::to_float(a, 0));
        a_bf16[sv] = acc.template to_vector<bf16>();
      }
      next.step();
      aie::accum<accfloat, PR> t = aie::mul(a_bf16[0].extract<PR>(0), b_col.get(0));
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
#pragma clang loop unroll(full)
        for (int cc = 0; cc < 8; cc++) {
          if (sv == 0 && cc == 0)
            continue;
          t = aie::mac(t, a_bf16[sv].extract<PR>(cc), b_col.get(sv * 8 + cc));
        }
      }
      // t in two bf16 parts (high, then what high leaves), each times the scales: narrowing t to
      // one bf16, as q4nx_accumulate does, would round away what 8 bits keep (cosine 0.9998
      // against the exact product; 6 bits of code over 32 in-features also pass bf16's 8)
      aie::vector<bf16, PR> hi = t.template to_vector<bf16>();
      aie::vector<bf16, PR> lo =
          aie::mac(t, hi, bf16(-1.0f)).template to_vector<bf16>();
      c_accum = aie::mac(c_accum, hi, a_scales);
      c_accum = aie::mac(c_accum, lo, a_scales);
    }
    aie::store_v(c + row, c_accum.template to_vector<float>());
  }
}

// The same for ROWS rows.
template <typename Block, typename Codes>
static inline void accumulate_rows(const Block *A, const bf16 *B, float *c, Codes codes) {
  int u = 0;
  AIE_LOOP_RANGE(MT / PR, MT / PR)
  for (int row = 0; row < MT; row += PR) {
    uint32_t scale_offset = row;
    aie::accum<accfloat, PR> c_accum[ROWS];
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; r++)
      c_accum[r].from_vector(aie::load_v<PR>(c + r * ACC_ROW + row));
    AIE_LOOP_RANGE(KT / 32, KT / 32)
    for (int sub = 0; sub < KT / 32; sub++) {
      aie::vector<bf16, PR> a_scales = aie::load_v<PR>(A->scales + scale_offset);
      scale_offset += MT;
      aie::vector<bf16, PR * 8> a_bf16[4];
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
        aie::vector<int8_t, PR * 8> a = codes(A, u + sv);
        aie::accum<accfloat, PR * 8> acc;
        acc.from_vector(aie::to_float(a, 0));
        a_bf16[sv] = acc.template to_vector<bf16>();
      }
      u += 4;
#pragma clang loop unroll(full)
      for (int r = 0; r < ROWS; r++) {
        aie::vector<bf16, 32> b_col = aie::load_v<32>(B + r * KT + 32 * sub);
        aie::accum<accfloat, PR> t = aie::mul(a_bf16[0].template extract<PR>(0), b_col.get(0));
#pragma clang loop unroll(full)
        for (int sv = 0; sv < 4; sv++) {
#pragma clang loop unroll(full)
          for (int cc = 0; cc < 8; cc++) {
            if (sv == 0 && cc == 0)
              continue;
            t = aie::mac(t, a_bf16[sv].template extract<PR>(cc), b_col.get(sv * 8 + cc));
          }
        }
        // the partial sum in two bf16 parts, as accumulate_one
        aie::vector<bf16, PR> hi = t.template to_vector<bf16>();
        aie::vector<bf16, PR> lo = aie::mac(t, hi, bf16(-1.0f)).template to_vector<bf16>();
        c_accum[r] = aie::mac(c_accum[r], hi, a_scales);
        c_accum[r] = aie::mac(c_accum[r], lo, a_scales);
      }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; r++)
      aie::store_v(c + r * ACC_ROW + row, c_accum[r].template to_vector<float>());
  }
}

// The calls (begin, block, end) of a format's GEMV of ROWS rows, as its one-row ones.
#define MV_ROWS_CALLS(fmt, Block, codes)                                            \
  void fmt##_mvr_begin(const bf16 *x, bf16 *sums, float *acc) {                     \
    aie::set_rounding(aie::rounding_mode::conv_even);                               \
    (void)x;                                                                        \
    (void)sums;                                                                     \
    for (int r = 0; r < ROWS; r++)                                                  \
      zero_256<float, OUT>(acc + r * ACC_ROW);                                      \
  }                                                                                 \
  void fmt##_mvr_block(const uint8_t *block, const bf16 *x, const bf16 *sums,       \
                       float *acc, int32_t kb, int32_t h) {                         \
    aie::set_rounding(aie::rounding_mode::conv_even);                               \
    (void)sums;                                                                     \
    if (kb == 0 && h == 0) /* a column block's first: no begin call a block */      \
      for (int r = 0; r < ROWS; r++)                                                \
        zero_256<float, 2 * MT>(acc + r * ACC_ROW);                                 \
    accumulate_rows(reinterpret_cast<const Block *>(block), x, acc + MT * h, codes); \
  }                                                                                 \
  void fmt##_mvr_end(float *acc, bf16 *y) {                                         \
    aie::set_rounding(aie::rounding_mode::conv_even);                               \
    for (int r = 0; r < ROWS; r++) {                                                \
      narrow_to_bf16<OUT>(y + r * OUT, acc + r * ACC_ROW);                          \
      zero_256<float, OUT>(acc + r * ACC_ROW);                                      \
    }                                                                               \
  }
