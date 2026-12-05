#include "textflag.h"

// NEON instructions Go's assembler does not know: d, n and m are vector register numbers.
#define SDOT(m, n, d) WORD $(0x4E809400 | (m)<<16 | (n)<<5 | (d))   // d.4S += n.16B · m.16B by 4
#define SCVTF4S(n, d) WORD $(0x4E21D800 | (n)<<5 | (d))             // .4S int32 to float32
#define FADDP4S(m, n, d) WORD $(0x6E20D400 | (m)<<16 | (n)<<5 | (d)) // pairwise
#define FADD4S(m, n, d) WORD $(0x4E20D400 | (m)<<16 | (n)<<5 | (d))
#define MUL16B(m, n, d) WORD $(0x4E209C00 | (m)<<16 | (n)<<5 | (d)) // d.16B = n.16B * m.16B
#define ZIP1B(m, n, d) WORD $(0x4E003800 | (m)<<16 | (n)<<5 | (d))  // d.16B = n.B[0], m.B[0], n.B[1], …
#define FCVTSH(n, d) WORD $(0x1EE24000 | (n)<<5 | (d))              // Sd = float32(Hn)
#define FMULE0(m, n, d) WORD $(0x4F809000 | (m)<<16 | (n)<<5 | (d)) // d.4S = n.4S * m.S[0]
// d.4S += n.4S * m.S[i]
#define FMLAEI(m, n, d, i) WORD $(0x4F801000 | ((i)&1)<<21 | ((i)>>1)<<11 | (m)<<16 | (n)<<5 | (d))

// The registers of a super block: V10 its sub blocks' k interleaved (k of sub block 2q, 2q+1 at
// bytes 2q, 2q+1), V11 the TBL's picks of the next block's k (2q ×8, 2q+1 ×8), V6 and V7 the
// blocks' scales times d. Constants: V27 15s, V28 2s, V29 the picks of block 0's k, V30 the
// levels (2c - top by c), V31 3s. R2 the vector's int8, read on.
//
// BLOCK: the block whose codes are XA and XB (the vector's positions 0-15 and 16-31: of each,
// lanes 0-7 the first sub block and 8-15 the second), its scale lane I of S, added to ACC.
#define BLOCK(XA, XB, xa, xb, s, i, acc) \
	VTBL V11.B16, [V10.B16], V16.B16 \
	VADD V28.B16, V11.B16, V11.B16 \
	VTBL XA.B16, [V30.B16], XA.B16 \
	VTBL XB.B16, [V30.B16], XB.B16 \
	MUL16B(16, xa, xa) \
	MUL16B(16, xb, xb) \
	VLD1.P 32(R2), [V17.B16, V18.B16] \
	VMOVI $0, V19.B16 \
	SDOT(17, xa, 19) \
	SDOT(18, xb, 19) \
	SCVTF4S(19, 19) \
	FMLAEI(s, 19, acc, i)

// FIELDS: a pair of blocks' 16 bytes of low bits VP into the codes' fields V12-V15 (the first
// block's positions 0-15, 16-31, the second's).
#define FIELDS(VP) \
	VAND V31.B16, VP.B16, V12.B16 \
	VUSHR $2, VP.B16, V13.B16 \
	VUSHR $4, VP.B16, V14.B16 \
	VUSHR $6, VP.B16, V15.B16 \
	VAND V31.B16, V13.B16, V13.B16 \
	VAND V31.B16, V14.B16, V14.B16

#define PAIR(s, ia, ib) \
	BLOCK(V12, V13, 12, 13, s, ia, 20) \
	BLOCK(V14, V15, 14, 15, s, ib, 24)

// HIGH0 and HIGH1: Q3's high bits of an even and an odd pair's fields from H, V26 4s (BIT's mask).
#define BIT16B(m, n, d) WORD $(0x6EA01C00 | (m)<<16 | (n)<<5 | (d)) // d = d where m is 0, n where 1
#define HIGH0(H, h) \
	BIT16B(26, h, 12) \
	VUSHR $1, H.B16, V25.B16 \
	BIT16B(26, 25, 13) \
	VUSHR $2, H.B16, V25.B16 \
	BIT16B(26, 25, 14) \
	VUSHR $3, H.B16, V25.B16 \
	BIT16B(26, 25, 15)

#define HIGH1(H) \
	VUSHR $4, H.B16, V25.B16 \
	BIT16B(26, 25, 12) \
	VUSHR $5, H.B16, V25.B16 \
	BIT16B(26, 25, 13) \
	VSHL $2, H.B16, V25.B16 \
	BIT16B(26, 25, 14) \
	VSHL $1, H.B16, V25.B16 \
	BIT16B(26, 25, 15)

// SUPER's end: the k and d after the codes (R0 on them), the scales.
#define KD \
	VLD1.P 8(R0), [V4.B8] \
	MOVHU.P 2(R0), R9 \
	FMOVS R9, F5 \
	FCVTSH(5, 5) \
	VLD1.P 32(R4), [V6.S4, V7.S4] \
	FMULE0(5, 6, 6) \
	FMULE0(5, 7, 7) \
	VAND V27.B16, V4.B16, V8.B16 \
	VUSHR $4, V4.B16, V9.B16 \
	ZIP1B(9, 8, 10) \
	VORR V29.B16, V29.B16, V11.B16

// func rowsQ2NEON(rows *byte, q *int8, s *float32, nsb, n int, out *float32, tab *byte)
// n rows of nsb super blocks of 74 bytes (64 of codes, 8 of k, d), one after another, with the
// vector q, s. tab: the picks of block 0's k (16 bytes), the levels (16).
TEXT ·rowsQ2NEON(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD q+8(FP), R1
	MOVD s+16(FP), R3
	MOVD nsb+24(FP), R5
	MOVD n+32(FP), R6
	MOVD out+40(FP), R7
	MOVD tab+48(FP), R8
	VLD1 (R8), [V29.B16, V30.B16]
	VMOVI $3, V31.B16
	VMOVI $2, V28.B16
	VMOVI $15, V27.B16
row2:
	MOVD R1, R2
	MOVD R3, R4
	MOVD R5, R10
	VMOVI $0, V20.B16
	VMOVI $0, V24.B16
sb2:
	VLD1.P 64(R0), [V0.B16, V1.B16, V2.B16, V3.B16]
	KD
	FIELDS(V0)
	PAIR(6, 0, 1)
	FIELDS(V1)
	PAIR(6, 2, 3)
	FIELDS(V2)
	PAIR(7, 0, 1)
	FIELDS(V3)
	PAIR(7, 2, 3)
	SUBS $1, R10, R10
	BNE sb2
	FADD4S(24, 20, 20)
	FADDP4S(20, 20, 20)
	FADDP4S(20, 20, 20)
	FMOVS.P F20, 4(R7)
	SUBS $1, R6, R6
	BNE row2
	RET

// func rowsQ3NEON(rows *byte, q *int8, s *float32, nsb, n int, out *float32, tab *byte)
// As rowsQ2NEON, of super blocks of 106 bytes (64 of the codes' low bits, 32 of their high bits,
// 8 of k, d).
TEXT ·rowsQ3NEON(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD q+8(FP), R1
	MOVD s+16(FP), R3
	MOVD nsb+24(FP), R5
	MOVD n+32(FP), R6
	MOVD out+40(FP), R7
	MOVD tab+48(FP), R8
	VLD1 (R8), [V29.B16, V30.B16]
	VMOVI $3, V31.B16
	VMOVI $2, V28.B16
	VMOVI $15, V27.B16
	VMOVI $4, V26.B16
row3:
	MOVD R1, R2
	MOVD R3, R4
	MOVD R5, R10
	VMOVI $0, V20.B16
	VMOVI $0, V24.B16
sb3:
	VLD1.P 64(R0), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 32(R0), [V22.B16, V23.B16]
	KD
	FIELDS(V0)
	HIGH0(V22, 22)
	PAIR(6, 0, 1)
	FIELDS(V1)
	HIGH1(V22)
	PAIR(6, 2, 3)
	FIELDS(V2)
	HIGH0(V23, 23)
	PAIR(7, 0, 1)
	FIELDS(V3)
	HIGH1(V23)
	PAIR(7, 2, 3)
	SUBS $1, R10, R10
	BNE sb3
	FADD4S(24, 20, 20)
	FADDP4S(20, 20, 20)
	FADDP4S(20, 20, 20)
	FMOVS.P F20, 4(R7)
	SUBS $1, R6, R6
	BNE row3
	RET
