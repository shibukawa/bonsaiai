#include "textflag.h"

// NEON instructions Go's assembler does not know (mxfp4_arm64.s has the others' notes): d, n and
// m are vector register numbers.
#define SDOT(m, n, d) WORD $(0x4E809400 | (m)<<16 | (n)<<5 | (d))    // d.4S += n.16B · m.16B by 4
#define SCVTF4S(n, d) WORD $(0x4E21D800 | (n)<<5 | (d))              // .4S int32 to float32
#define FADDP4S(m, n, d) WORD $(0x6E20D400 | (m)<<16 | (n)<<5 | (d)) // pairwise
#define FADD4S(m, n, d) WORD $(0x4E20D400 | (m)<<16 | (n)<<5 | (d))
#define FMUL4S(m, n, d) WORD $(0x6E20DC00 | (m)<<16 | (n)<<5 | (d))  // d.4S = n.4S * m.4S
#define FMLA4S(m, n, d) WORD $(0x4E20CC00 | (m)<<16 | (n)<<5 | (d))  // d.4S += n.4S * m.4S
#define ADDP4S(m, n, d) WORD $(0x4EA0BC00 | (m)<<16 | (n)<<5 | (d))  // d = n0+n1, n2+n3, m0+m1, m2+m3
#define USHLL7(n, d) WORD $(0x2F0FA400 | (n)<<5 | (d))               // d.8H = n.8B << 7
#define FCVTL(n, d) WORD $(0x0E217800 | (n)<<5 | (d))                // d.4S = n.4H fp16 to fp32
#define FCVTL2(n, d) WORD $(0x4E217800 | (n)<<5 | (d))               // d.4S = n.8H's upper fp16 to fp32
#define ZIP1S(m, n, d) WORD $(0x4E803800 | (m)<<16 | (n)<<5 | (d))   // d = n0 m0 n1 m1
#define ZIP2S(m, n, d) WORD $(0x4E807800 | (m)<<16 | (n)<<5 | (d))   // d = n2 m2 n3 m3

// func mvNVNEON(w, s *byte, q *int8, vs *float32, nb, rows int, lut *int8, out *float32)
// For each of rows rows of nb blocks of 32 values (nb a multiple of 4): w 16 bytes a block, s 2
// FP8 bytes a block (its first and last 16 values'), q the vector's int8 values (32 a block,
// evens then odds) and vs its scales, each twice (the two halves' of a block, as the scales). out is the sum over the blocks of the doubled values'
// products, the two halves' sums each times its scale over 256 (an FP8 byte shifted into fp16's
// exponent and mantissa) and the block's vs: RowsNV multiplies it by 128 and the tensor's factor.
// SDOT's four sums are of 4 bytes each, the first two of a block's first 8 bytes (its first 16
// values): ADDP of two blocks' sums is their halves' sums, in the order of their scales.
TEXT ·mvNVNEON(SB), NOSPLIT, $0-64
	MOVD w+0(FP), R0
	MOVD s+8(FP), R1
	MOVD q+16(FP), R10
	MOVD vs+24(FP), R11
	MOVD nb+32(FP), R12
	MOVD rows+40(FP), R7
	MOVD lut+48(FP), R5
	MOVD out+56(FP), R8
	VLD1 (R5), [V30.B16]
	VMOVI $15, V31.B16
nvrow:
	MOVD R10, R2
	MOVD R11, R3
	MOVD R12, R4
	VMOVI $0, V8.B16
	VMOVI $0, V9.B16
nvquad:
	VLD1.P 64(R0), [V20.B16, V21.B16, V22.B16, V23.B16]
	VLD1.P 64(R2), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 64(R2), [V4.B16, V5.B16, V6.B16, V7.B16]
	FMOVD.P 8(R1), F24
	VLD1.P 32(R3), [V28.S4, V29.S4]
	USHLL7(24, 24)
	FCVTL(24, 25)
	FCVTL2(24, 26)
	FMUL4S(28, 25, 25)
	FMUL4S(29, 26, 26)
	VAND V31.B16, V20.B16, V16.B16
	VUSHR $4, V20.B16, V17.B16
	VAND V31.B16, V21.B16, V18.B16
	VUSHR $4, V21.B16, V19.B16
	VAND V31.B16, V22.B16, V12.B16
	VUSHR $4, V22.B16, V13.B16
	VAND V31.B16, V23.B16, V14.B16
	VUSHR $4, V23.B16, V15.B16
	VTBL V16.B16, [V30.B16], V16.B16
	VTBL V17.B16, [V30.B16], V17.B16
	VTBL V18.B16, [V30.B16], V18.B16
	VTBL V19.B16, [V30.B16], V19.B16
	VTBL V12.B16, [V30.B16], V12.B16
	VTBL V13.B16, [V30.B16], V13.B16
	VTBL V14.B16, [V30.B16], V14.B16
	VTBL V15.B16, [V30.B16], V15.B16
	VMOVI $0, V20.B16
	VMOVI $0, V21.B16
	VMOVI $0, V22.B16
	VMOVI $0, V23.B16
	SDOT(0, 16, 20)
	SDOT(2, 18, 21)
	SDOT(4, 12, 22)
	SDOT(6, 14, 23)
	SDOT(1, 17, 20)
	SDOT(3, 19, 21)
	SDOT(5, 13, 22)
	SDOT(7, 15, 23)
	ADDP4S(21, 20, 20)
	ADDP4S(23, 22, 22)
	SCVTF4S(20, 20)
	SCVTF4S(22, 22)
	FMLA4S(25, 20, 8)
	FMLA4S(26, 22, 9)
	SUBS $4, R4, R4
	BNE nvquad
	FADD4S(9, 8, 8)
	FADDP4S(8, 8, 8)
	FADDP4S(8, 8, 8)
	FMOVS.P F8, 4(R8)
	SUBS $1, R7, R7
	BNE nvrow
	RET

// func mvQ8NEON(w, s *byte, q *int8, vs *float32, nb, rows int, out *float32)
// For each of rows rows of nb blocks of 32 int8 values (nb a multiple of 4, the values in q's
// order): w 32 bytes a block, s an fp16 scale a block; q and vs the vector's. out is the sum over
// the blocks of the products times the block's scale and vs.
TEXT ·mvQ8NEON(SB), NOSPLIT, $0-56
	MOVD w+0(FP), R0
	MOVD s+8(FP), R1
	MOVD q+16(FP), R10
	MOVD vs+24(FP), R11
	MOVD nb+32(FP), R12
	MOVD rows+40(FP), R7
	MOVD out+48(FP), R8
q8row:
	MOVD R10, R2
	MOVD R11, R3
	MOVD R12, R4
	VMOVI $0, V8.B16
q8quad:
	VLD1.P 64(R0), [V16.B16, V17.B16, V18.B16, V19.B16]
	VLD1.P 64(R0), [V20.B16, V21.B16, V22.B16, V23.B16]
	VLD1.P 64(R2), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 64(R2), [V4.B16, V5.B16, V6.B16, V7.B16]
	FMOVD.P 8(R1), F24
	VLD1.P 16(R3), [V27.S4]
	FCVTL(24, 25)
	FMUL4S(27, 25, 25)
	VMOVI $0, V10.B16
	VMOVI $0, V11.B16
	VMOVI $0, V12.B16
	VMOVI $0, V13.B16
	SDOT(0, 16, 10)
	SDOT(2, 18, 11)
	SDOT(4, 20, 12)
	SDOT(6, 22, 13)
	SDOT(1, 17, 10)
	SDOT(3, 19, 11)
	SDOT(5, 21, 12)
	SDOT(7, 23, 13)
	ADDP4S(11, 10, 10)
	ADDP4S(13, 12, 12)
	ADDP4S(12, 10, 10)
	SCVTF4S(10, 10)
	FMLA4S(25, 10, 8)
	SUBS $4, R4, R4
	BNE q8quad
	FADDP4S(8, 8, 8)
	FADDP4S(8, 8, 8)
	FMOVS.P F8, 4(R8)
	SUBS $1, R7, R7
	BNE q8row
	RET

#define SMMLA(m, n, d) WORD $(0x4E80A400 | (m)<<16 | (n)<<5 | (d))  // d.4S += n (2x8 int8) · m (2x8)ᵀ
#define ZIP1D(m, n, d) WORD $(0x4EC03800 | (m)<<16 | (n)<<5 | (d))  // d = n.D[0], m.D[0]
#define ZIP2D(m, n, d) WORD $(0x4EC07800 | (m)<<16 | (n)<<5 | (d))  // d = n.D[1], m.D[1]

// func mmNV28NEON(w0, w1, s0, s1 *byte, q *[4]*int8, sv *[4]*float32, nb int, lut *int8, out *[16]float32)
// mm28NEON's SMMLA for NVFP4: two rows (w0, s0 and w1, s1: a block's 16 bytes, its two FP8
// scales) with four pairs of vectors (q[k], sv[k]: pairVec). A block's first 16 values are its
// bytes 0-7 and the vector's segments 0 and 2 (evens, odds), its last 16 the bytes 8-15 and
// segments 1 and 3: each half's SMMLA into an accumulator of its own, times its scale (the FP8
// byte shifted into fp16, the value over 256). out[4k..4k+3] is pair k's r0a r0b r1a r1b: the
// doubled values' sums over 256. nb even.
TEXT ·mmNV28NEON(SB), NOSPLIT, $0-72
	MOVD w0+0(FP), R0
	MOVD w1+8(FP), R1
	MOVD s0+16(FP), R2
	MOVD s1+24(FP), R3
	MOVD q+32(FP), R16
	MOVD sv+40(FP), R17
	MOVD nb+48(FP), R12
	MOVD lut+56(FP), R13
	MOVD 0(R16), R4
	MOVD 8(R16), R5
	MOVD 16(R16), R6
	MOVD 24(R16), R7
	MOVD 0(R17), R8
	MOVD 8(R17), R9
	MOVD 16(R17), R10
	MOVD 24(R17), R11
	VLD1 (R13), [V30.B16]
	VMOVI $15, V31.B16
	VMOVI $0, V24.B16
	VMOVI $0, V25.B16
	VMOVI $0, V26.B16
	VMOVI $0, V27.B16
mmnv:
	VLD1.P 32(R0), [V0.B16, V1.B16]
	VLD1.P 32(R1), [V2.B16, V3.B16]
	// the two blocks' scales of each row: r0 A0 A1 B0 B1 in V7, r1's in V6 (float32, over 256)
	MOVWU.P 4(R2), R14
	MOVWU.P 4(R3), R15
	ORR R15<<32, R14, R14
	VMOV R14, V6.D[0]
	USHLL7(6, 6)
	FCVTL(6, 7)
	FCVTL2(6, 6)
	VAND V31.B16, V0.B16, V4.B16
	VUSHR $4, V0.B16, V5.B16
	VAND V31.B16, V2.B16, V8.B16
	VUSHR $4, V2.B16, V9.B16
	VTBL V4.B16, [V30.B16], V4.B16
	VTBL V5.B16, [V30.B16], V5.B16
	VTBL V8.B16, [V30.B16], V8.B16
	VTBL V9.B16, [V30.B16], V9.B16
	ZIP1D(8, 4, 16)
	ZIP2D(8, 4, 17)
	ZIP1D(9, 5, 18)
	ZIP2D(9, 5, 19)
	VAND V31.B16, V1.B16, V4.B16
	VUSHR $4, V1.B16, V5.B16
	VAND V31.B16, V3.B16, V8.B16
	VUSHR $4, V3.B16, V9.B16
	VTBL V4.B16, [V30.B16], V4.B16
	VTBL V5.B16, [V30.B16], V5.B16
	VTBL V8.B16, [V30.B16], V8.B16
	VTBL V9.B16, [V30.B16], V9.B16
	ZIP1D(8, 4, 20)
	ZIP2D(8, 4, 21)
	ZIP1D(9, 5, 22)
	ZIP2D(9, 5, 23)
	// SA0 SA1 SB0 SB1: a half's scale for the SMMLA's r0 r0 r1 r1
	ZIP1S(6, 7, 8) // r0A0 r1A0 r0A1 r1A1
	ZIP2S(6, 7, 9) // r0B0 r1B0 r0B1 r1B1
	ZIP1S(8, 8, 6) // SA0
	ZIP2S(8, 8, 7) // SA1
	ZIP1S(9, 9, 8) // SB0
	ZIP2S(9, 9, 9) // SB1
	// block A, pairs 0 to 3
	VLD1.P 64(R4), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 16(R8), [V4.S4]
	VMOVI $0, V5.B16
	VMOVI $0, V28.B16
	SMMLA(0, 16, 5)
	SMMLA(2, 18, 5)
	SMMLA(1, 17, 28)
	SMMLA(3, 19, 28)
	SCVTF4S(5, 5)
	SCVTF4S(28, 28)
	FMUL4S(6, 5, 5)
	FMLA4S(7, 28, 5)
	FMLA4S(4, 5, 24)
	VLD1.P 64(R5), [V10.B16, V11.B16, V12.B16, V13.B16]
	VLD1.P 16(R9), [V14.S4]
	VMOVI $0, V15.B16
	VMOVI $0, V29.B16
	SMMLA(10, 16, 15)
	SMMLA(12, 18, 15)
	SMMLA(11, 17, 29)
	SMMLA(13, 19, 29)
	SCVTF4S(15, 15)
	SCVTF4S(29, 29)
	FMUL4S(6, 15, 15)
	FMLA4S(7, 29, 15)
	FMLA4S(14, 15, 25)
	VLD1.P 64(R6), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 16(R10), [V4.S4]
	VMOVI $0, V5.B16
	VMOVI $0, V28.B16
	SMMLA(0, 16, 5)
	SMMLA(2, 18, 5)
	SMMLA(1, 17, 28)
	SMMLA(3, 19, 28)
	SCVTF4S(5, 5)
	SCVTF4S(28, 28)
	FMUL4S(6, 5, 5)
	FMLA4S(7, 28, 5)
	FMLA4S(4, 5, 26)
	VLD1.P 64(R7), [V10.B16, V11.B16, V12.B16, V13.B16]
	VLD1.P 16(R11), [V14.S4]
	VMOVI $0, V15.B16
	VMOVI $0, V29.B16
	SMMLA(10, 16, 15)
	SMMLA(12, 18, 15)
	SMMLA(11, 17, 29)
	SMMLA(13, 19, 29)
	SCVTF4S(15, 15)
	SCVTF4S(29, 29)
	FMUL4S(6, 15, 15)
	FMLA4S(7, 29, 15)
	FMLA4S(14, 15, 27)
	// block B, pairs 0 to 3
	VLD1.P 64(R4), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 16(R8), [V4.S4]
	VMOVI $0, V5.B16
	VMOVI $0, V28.B16
	SMMLA(0, 20, 5)
	SMMLA(2, 22, 5)
	SMMLA(1, 21, 28)
	SMMLA(3, 23, 28)
	SCVTF4S(5, 5)
	SCVTF4S(28, 28)
	FMUL4S(8, 5, 5)
	FMLA4S(9, 28, 5)
	FMLA4S(4, 5, 24)
	VLD1.P 64(R5), [V10.B16, V11.B16, V12.B16, V13.B16]
	VLD1.P 16(R9), [V14.S4]
	VMOVI $0, V15.B16
	VMOVI $0, V29.B16
	SMMLA(10, 20, 15)
	SMMLA(12, 22, 15)
	SMMLA(11, 21, 29)
	SMMLA(13, 23, 29)
	SCVTF4S(15, 15)
	SCVTF4S(29, 29)
	FMUL4S(8, 15, 15)
	FMLA4S(9, 29, 15)
	FMLA4S(14, 15, 25)
	VLD1.P 64(R6), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 16(R10), [V4.S4]
	VMOVI $0, V5.B16
	VMOVI $0, V28.B16
	SMMLA(0, 20, 5)
	SMMLA(2, 22, 5)
	SMMLA(1, 21, 28)
	SMMLA(3, 23, 28)
	SCVTF4S(5, 5)
	SCVTF4S(28, 28)
	FMUL4S(8, 5, 5)
	FMLA4S(9, 28, 5)
	FMLA4S(4, 5, 26)
	VLD1.P 64(R7), [V10.B16, V11.B16, V12.B16, V13.B16]
	VLD1.P 16(R11), [V14.S4]
	VMOVI $0, V15.B16
	VMOVI $0, V29.B16
	SMMLA(10, 20, 15)
	SMMLA(12, 22, 15)
	SMMLA(11, 21, 29)
	SMMLA(13, 23, 29)
	SCVTF4S(15, 15)
	SCVTF4S(29, 29)
	FMUL4S(8, 15, 15)
	FMLA4S(9, 29, 15)
	FMLA4S(14, 15, 27)
	SUBS $2, R12, R12
	BNE mmnv
	MOVD out+64(FP), R14
	VST1 [V24.S4, V25.S4, V26.S4, V27.S4], (R14)
	RET

// func mvQ2NEON(w, s *byte, q *int8, vs *float32, nb, rows int, lut *int8, out *float32)
// mvQ8NEON for Q2 rows: a block's 8 bytes of 2 bit codes made its 32 int8 values by lut (the
// codes' values -3 -1 1 3) in q's order: a byte's bits 0-1 the evens 0-7, 2-3 the evens 8-15,
// 4-5 the odds 0-7, 6-7 the odds 8-15 (mxfp4.Q2). nb a multiple of 4.
TEXT ·mvQ2NEON(SB), NOSPLIT, $0-64
	MOVD w+0(FP), R0
	MOVD s+8(FP), R1
	MOVD q+16(FP), R10
	MOVD vs+24(FP), R11
	MOVD nb+32(FP), R12
	MOVD rows+40(FP), R7
	MOVD lut+48(FP), R13
	MOVD out+56(FP), R8
	VLD1 (R13), [V30.B16]
	VMOVI $3, V31.B16
q2row:
	MOVD R10, R2
	MOVD R11, R3
	MOVD R12, R4
	VMOVI $0, V8.B16
q2quad:
	VLD1.P 32(R0), [V28.B16, V29.B16]
	// blocks 0 and 1 (V28) into V16-V19, as mvQ8NEON's: a block's evens then its odds
	VAND V31.B16, V28.B16, V9.B16
	VUSHR $2, V28.B16, V14.B16
	VAND V31.B16, V14.B16, V14.B16
	VUSHR $4, V28.B16, V15.B16
	VAND V31.B16, V15.B16, V15.B16
	VUSHR $6, V28.B16, V26.B16
	VTBL V9.B16, [V30.B16], V9.B16
	VTBL V14.B16, [V30.B16], V14.B16
	VTBL V15.B16, [V30.B16], V15.B16
	VTBL V26.B16, [V30.B16], V26.B16
	ZIP1D(14, 9, 16)
	ZIP1D(26, 15, 17)
	ZIP2D(14, 9, 18)
	ZIP2D(26, 15, 19)
	// blocks 2 and 3 (V29) into V20-V23
	VAND V31.B16, V29.B16, V9.B16
	VUSHR $2, V29.B16, V14.B16
	VAND V31.B16, V14.B16, V14.B16
	VUSHR $4, V29.B16, V15.B16
	VAND V31.B16, V15.B16, V15.B16
	VUSHR $6, V29.B16, V26.B16
	VTBL V9.B16, [V30.B16], V9.B16
	VTBL V14.B16, [V30.B16], V14.B16
	VTBL V15.B16, [V30.B16], V15.B16
	VTBL V26.B16, [V30.B16], V26.B16
	ZIP1D(14, 9, 20)
	ZIP1D(26, 15, 21)
	ZIP2D(14, 9, 22)
	ZIP2D(26, 15, 23)
	VLD1.P 64(R2), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 64(R2), [V4.B16, V5.B16, V6.B16, V7.B16]
	FMOVD.P 8(R1), F24
	VLD1.P 16(R3), [V27.S4]
	FCVTL(24, 25)
	FMUL4S(27, 25, 25)
	VMOVI $0, V10.B16
	VMOVI $0, V11.B16
	VMOVI $0, V12.B16
	VMOVI $0, V13.B16
	SDOT(0, 16, 10)
	SDOT(2, 18, 11)
	SDOT(4, 20, 12)
	SDOT(6, 22, 13)
	SDOT(1, 17, 10)
	SDOT(3, 19, 11)
	SDOT(5, 21, 12)
	SDOT(7, 23, 13)
	ADDP4S(11, 10, 10)
	ADDP4S(13, 12, 12)
	ADDP4S(12, 10, 10)
	SCVTF4S(10, 10)
	FMLA4S(25, 10, 8)
	SUBS $4, R4, R4
	BNE q2quad
	FADDP4S(8, 8, 8)
	FADDP4S(8, 8, 8)
	FMOVS.P F8, 4(R8)
	SUBS $1, R7, R7
	BNE q2row
	RET
