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

// Four vectors at once (rows4Q2NEON, rows4Q3NEON): a row's blocks unpacked once, their dot
// products with each vector. Registers: V0 a pair's low bits, V1 Q3's high bits, V2-V5 the
// pair's fields, V6 a block's k, V7 the super block's k bytes, V10 them interleaved, V11 the
// picks, V12-V15 four blocks' scales times d of each vector, V17 d, V18-V20 a product, V21-V24
// the vectors' sums; V26-V31 the constants as above. R5-R8 the vectors' int8, R13-R16 their
// scales, R19-R22 their outputs.
#define DOT1(RQ, s, acc, lane, xa, xb) \
	VLD1.P 32(RQ), [V19.B16, V20.B16] \
	VMOVI $0, V18.B16 \
	SDOT(19, xa, 18) \
	SDOT(20, xb, 18) \
	SCVTF4S(18, 18) \
	FMLAEI(s, 18, acc, lane)

#define BLOCK4(XA, XB, xa, xb, lane) \
	VTBL V11.B16, [V10.B16], V6.B16 \
	VADD V28.B16, V11.B16, V11.B16 \
	VTBL XA.B16, [V30.B16], XA.B16 \
	VTBL XB.B16, [V30.B16], XB.B16 \
	MUL16B(6, xa, xa) \
	MUL16B(6, xb, xb) \
	DOT1(R5, 12, 21, lane, xa, xb) \
	DOT1(R6, 13, 22, lane, xa, xb) \
	DOT1(R7, 14, 23, lane, xa, xb) \
	DOT1(R8, 15, 24, lane, xa, xb)

#define FIELDS4 \
	VAND V31.B16, V0.B16, V2.B16 \
	VUSHR $2, V0.B16, V3.B16 \
	VUSHR $4, V0.B16, V4.B16 \
	VUSHR $6, V0.B16, V5.B16 \
	VAND V31.B16, V3.B16, V3.B16 \
	VAND V31.B16, V4.B16, V4.B16

#define HIGH04 \
	BIT16B(26, 1, 2) \
	VUSHR $1, V1.B16, V25.B16 \
	BIT16B(26, 25, 3) \
	VUSHR $2, V1.B16, V25.B16 \
	BIT16B(26, 25, 4) \
	VUSHR $3, V1.B16, V25.B16 \
	BIT16B(26, 25, 5)

#define HIGH14 \
	VUSHR $4, V1.B16, V25.B16 \
	BIT16B(26, 25, 2) \
	VUSHR $5, V1.B16, V25.B16 \
	BIT16B(26, 25, 3) \
	VSHL $2, V1.B16, V25.B16 \
	BIT16B(26, 25, 4) \
	VSHL $1, V1.B16, V25.B16 \
	BIT16B(26, 25, 5)

// SCALES4: the next four blocks' scales of each vector, times d.
#define SCALES4 \
	VLD1.P 16(R13), [V12.S4] \
	VLD1.P 16(R14), [V13.S4] \
	VLD1.P 16(R15), [V14.S4] \
	VLD1.P 16(R16), [V15.S4] \
	FMULE0(17, 12, 12) \
	FMULE0(17, 13, 13) \
	FMULE0(17, 14, 14) \
	FMULE0(17, 15, 15)

// KD4(ks, d): the super block's k (at R0+ks) interleaved, its d (at R0+d).
#define KD4(ks, d) \
	MOVHU d(R0), R17 \
	FMOVS R17, F17 \
	FCVTSH(17, 17) \
	MOVD ks(R0), R17 \
	VMOV R17, V7.D[0] \
	VAND V27.B16, V7.B16, V8.B16 \
	VUSHR $4, V7.B16, V9.B16 \
	ZIP1B(9, 8, 10) \
	VORR V29.B16, V29.B16, V11.B16

#define LOADPAIR(off) \
	ADD $off, R0, R17 \
	VLD1 (R17), [V0.B16]

#define LOADHIGH(off) \
	ADD $off, R0, R17 \
	VLD1 (R17), [V1.B16]

// ARGS4: the arguments of rows4Q2NEON and rows4Q3NEON (rows *byte, q *[4]*int8, s *[4]*float32,
// nsb, n int, out *[4]*float32, tab *byte), the constants loaded.
#define ARGS4 \
	MOVD rows+0(FP), R0 \
	MOVD q+8(FP), R17 \
	MOVD 0(R17), R1 \
	MOVD 8(R17), R2 \
	MOVD 16(R17), R3 \
	MOVD 24(R17), R4 \
	MOVD s+16(FP), R17 \
	MOVD 0(R17), R9 \
	MOVD 8(R17), R10 \
	MOVD 16(R17), R11 \
	MOVD 24(R17), R12 \
	MOVD nsb+24(FP), R23 \
	MOVD n+32(FP), R24 \
	MOVD out+40(FP), R17 \
	MOVD 0(R17), R19 \
	MOVD 8(R17), R20 \
	MOVD 16(R17), R21 \
	MOVD 24(R17), R22 \
	MOVD tab+48(FP), R17 \
	VLD1 (R17), [V29.B16, V30.B16] \
	VMOVI $3, V31.B16 \
	VMOVI $2, V28.B16 \
	VMOVI $15, V27.B16 \
	VMOVI $4, V26.B16

#define ROWSTART4 \
	MOVD R1, R5 \
	MOVD R2, R6 \
	MOVD R3, R7 \
	MOVD R4, R8 \
	MOVD R9, R13 \
	MOVD R10, R14 \
	MOVD R11, R15 \
	MOVD R12, R16 \
	MOVD R23, R25 \
	VMOVI $0, V21.B16 \
	VMOVI $0, V22.B16 \
	VMOVI $0, V23.B16 \
	VMOVI $0, V24.B16

#define ROWEND4 \
	FADDP4S(21, 21, 21) \
	FADDP4S(21, 21, 21) \
	FADDP4S(22, 22, 22) \
	FADDP4S(22, 22, 22) \
	FADDP4S(23, 23, 23) \
	FADDP4S(23, 23, 23) \
	FADDP4S(24, 24, 24) \
	FADDP4S(24, 24, 24) \
	FMOVS.P F21, 4(R19) \
	FMOVS.P F22, 4(R20) \
	FMOVS.P F23, 4(R21) \
	FMOVS.P F24, 4(R22)

// func rows4Q2NEON(rows *byte, q *[4]*int8, s *[4]*float32, nsb, n int, out *[4]*float32, tab *byte)
TEXT ·rows4Q2NEON(SB), NOSPLIT, $0-56
	ARGS4
row42:
	ROWSTART4
sb42:
	KD4(64, 72)
	SCALES4
	LOADPAIR(0)
	FIELDS4
	BLOCK4(V2, V3, 2, 3, 0)
	BLOCK4(V4, V5, 4, 5, 1)
	LOADPAIR(16)
	FIELDS4
	BLOCK4(V2, V3, 2, 3, 2)
	BLOCK4(V4, V5, 4, 5, 3)
	SCALES4
	LOADPAIR(32)
	FIELDS4
	BLOCK4(V2, V3, 2, 3, 0)
	BLOCK4(V4, V5, 4, 5, 1)
	LOADPAIR(48)
	FIELDS4
	BLOCK4(V2, V3, 2, 3, 2)
	BLOCK4(V4, V5, 4, 5, 3)
	ADD $74, R0, R0
	SUBS $1, R25, R25
	BNE sb42
	ROWEND4
	SUBS $1, R24, R24
	BNE row42
	RET

// func rows4Q3NEON(rows *byte, q *[4]*int8, s *[4]*float32, nsb, n int, out *[4]*float32, tab *byte)
TEXT ·rows4Q3NEON(SB), NOSPLIT, $0-56
	ARGS4
row43:
	ROWSTART4
sb43:
	KD4(96, 104)
	SCALES4
	LOADHIGH(64)
	LOADPAIR(0)
	FIELDS4
	HIGH04
	BLOCK4(V2, V3, 2, 3, 0)
	BLOCK4(V4, V5, 4, 5, 1)
	LOADPAIR(16)
	FIELDS4
	HIGH14
	BLOCK4(V2, V3, 2, 3, 2)
	BLOCK4(V4, V5, 4, 5, 3)
	SCALES4
	LOADHIGH(80)
	LOADPAIR(32)
	FIELDS4
	HIGH04
	BLOCK4(V2, V3, 2, 3, 0)
	BLOCK4(V4, V5, 4, 5, 1)
	LOADPAIR(48)
	FIELDS4
	HIGH14
	BLOCK4(V2, V3, 2, 3, 2)
	BLOCK4(V4, V5, 4, 5, 3)
	ADD $106, R0, R0
	SUBS $1, R25, R25
	BNE sb43
	ROWEND4
	SUBS $1, R24, R24
	BNE row43
	RET

// Decoding to int8 (decodeQ2NEON, decodeQ3NEON): a row's blocks as BLOCK4 unpacks them, each
// value k·level, stored 32 bytes a block at R1, and the super block's d at R2 once a block.
#define DECBLOCK(XA, XB, xa, xb) \
	VTBL V11.B16, [V10.B16], V6.B16 \
	VADD V28.B16, V11.B16, V11.B16 \
	VTBL XA.B16, [V30.B16], XA.B16 \
	VTBL XB.B16, [V30.B16], XB.B16 \
	MUL16B(6, xa, xa) \
	MUL16B(6, xb, xb) \
	VST1.P [XA.B16, XB.B16], 32(R1)

#define DECD \
	FMOVS.P F17, 4(R2) \
	FMOVS.P F17, 4(R2) \
	FMOVS.P F17, 4(R2) \
	FMOVS.P F17, 4(R2) \
	FMOVS.P F17, 4(R2) \
	FMOVS.P F17, 4(R2) \
	FMOVS.P F17, 4(R2) \
	FMOVS.P F17, 4(R2)

// func decodeQ2NEON(rows *byte, nsb int, dst *int8, ws *float32, tab *byte)
// nsb super blocks (of rows one after another) into dst (256 a super block) and ws (8 each).
TEXT ·decodeQ2NEON(SB), NOSPLIT, $0-40
	MOVD rows+0(FP), R0
	MOVD nsb+8(FP), R23
	MOVD dst+16(FP), R1
	MOVD ws+24(FP), R2
	MOVD tab+32(FP), R17
	VLD1 (R17), [V29.B16, V30.B16]
	VMOVI $3, V31.B16
	VMOVI $2, V28.B16
	VMOVI $15, V27.B16
	VMOVI $4, V26.B16
dsb2:
	KD4(64, 72)
	LOADPAIR(0)
	FIELDS4
	DECBLOCK(V2, V3, 2, 3)
	DECBLOCK(V4, V5, 4, 5)
	LOADPAIR(16)
	FIELDS4
	DECBLOCK(V2, V3, 2, 3)
	DECBLOCK(V4, V5, 4, 5)
	LOADPAIR(32)
	FIELDS4
	DECBLOCK(V2, V3, 2, 3)
	DECBLOCK(V4, V5, 4, 5)
	LOADPAIR(48)
	FIELDS4
	DECBLOCK(V2, V3, 2, 3)
	DECBLOCK(V4, V5, 4, 5)
	DECD
	ADD $74, R0, R0
	SUBS $1, R23, R23
	BNE dsb2
	RET

// func decodeQ3NEON(rows *byte, nsb int, dst *int8, ws *float32, tab *byte)
TEXT ·decodeQ3NEON(SB), NOSPLIT, $0-40
	MOVD rows+0(FP), R0
	MOVD nsb+8(FP), R23
	MOVD dst+16(FP), R1
	MOVD ws+24(FP), R2
	MOVD tab+32(FP), R17
	VLD1 (R17), [V29.B16, V30.B16]
	VMOVI $3, V31.B16
	VMOVI $2, V28.B16
	VMOVI $15, V27.B16
	VMOVI $4, V26.B16
dsb3:
	KD4(96, 104)
	LOADHIGH(64)
	LOADPAIR(0)
	FIELDS4
	HIGH04
	DECBLOCK(V2, V3, 2, 3)
	DECBLOCK(V4, V5, 4, 5)
	LOADPAIR(16)
	FIELDS4
	HIGH14
	DECBLOCK(V2, V3, 2, 3)
	DECBLOCK(V4, V5, 4, 5)
	LOADHIGH(80)
	LOADPAIR(32)
	FIELDS4
	HIGH04
	DECBLOCK(V2, V3, 2, 3)
	DECBLOCK(V4, V5, 4, 5)
	LOADPAIR(48)
	FIELDS4
	HIGH14
	DECBLOCK(V2, V3, 2, 3)
	DECBLOCK(V4, V5, 4, 5)
	DECD
	ADD $106, R0, R0
	SUBS $1, R23, R23
	BNE dsb3
	RET
