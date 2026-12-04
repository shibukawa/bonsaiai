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
