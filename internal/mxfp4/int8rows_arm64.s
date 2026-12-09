#include "textflag.h"

// (the instructions as mxfp4_arm64.s defines them)
#define SCVTF4S(n, d) WORD $(0x4E21D800 | (n)<<5 | (d))             // .4S int32 to float32
#define SMMLA(m, n, d) WORD $(0x4E80A400 | (m)<<16 | (n)<<5 | (d))  // d.4S += n (2x8 int8) · m (2x8)ᵀ
#define ZIP1D(m, n, d) WORD $(0x4EC03800 | (m)<<16 | (n)<<5 | (d))  // d = n.D[0], m.D[0]
#define ZIP2D(m, n, d) WORD $(0x4EC07800 | (m)<<16 | (n)<<5 | (d))  // d = n.D[1], m.D[1]
#define FMUL4S(m, n, d) WORD $(0x6E20DC00 | (m)<<16 | (n)<<5 | (d)) // d.4S = n.4S * m.4S
#define FMLA4S(m, n, d) WORD $(0x4E20CC00 | (m)<<16 | (n)<<5 | (d)) // d.4S += n.4S * m.4S
#define TRN1S(m, n, d) WORD $(0x4E802800 | (m)<<16 | (n)<<5 | (d))  // d = n0 m0 n2 m2
#define TRN2S(m, n, d) WORD $(0x4E806800 | (m)<<16 | (n)<<5 | (d))  // d = n1 m1 n3 m3

// func mmI8NEON(w0, w1 *int8, ws0, ws1 *float32, q *[4]*int8, s *[4]*float32, nb int, out *[16]float32)
// mm28NEON of two rows of int8 weights (w0, w1: 32 a block in a Vec's order) with a scale a
// block (ws0, ws1), not MXFP4: the rows of another format decoded once (internal/lowbit's
// DecodeI8) for 8 vectors at a time. out[4k..4k+3] is pair k's r0a r0b r1a r1b (not doubled).
// nb even.
TEXT ·mmI8NEON(SB), NOSPLIT, $0-64
	MOVD w0+0(FP), R0
	MOVD w1+8(FP), R1
	MOVD ws0+16(FP), R2
	MOVD ws1+24(FP), R3
	MOVD q+32(FP), R16
	MOVD s+40(FP), R17
	MOVD nb+48(FP), R12
	MOVD 0(R16), R4
	MOVD 8(R16), R5
	MOVD 16(R16), R6
	MOVD 24(R16), R7
	MOVD 0(R17), R8
	MOVD 8(R17), R9
	MOVD 16(R17), R10
	MOVD 24(R17), R11
	VMOVI $0, V24.B16
	VMOVI $0, V25.B16
	VMOVI $0, V26.B16
	VMOVI $0, V27.B16
mi8:
	VLD1.P 64(R0), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 64(R1), [V8.B16, V9.B16, V10.B16, V11.B16]
	ZIP1D(8, 0, 16)
	ZIP2D(8, 0, 17)
	ZIP1D(9, 1, 18)
	ZIP2D(9, 1, 19)
	ZIP1D(10, 2, 20)
	ZIP2D(10, 2, 21)
	ZIP1D(11, 3, 22)
	ZIP2D(11, 3, 23)
	MOVD.P 8(R2), R14
	MOVD.P 8(R3), R15
	VMOV R14, V6.D[0]
	VMOV R15, V6.D[1]
	TRN1S(6, 6, 7)
	TRN2S(6, 6, 6)
	VLD1.P 64(R4), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 16(R8), [V4.S4]
	VMOVI $0, V5.B16
	SMMLA(0, 16, 5)
	SMMLA(2, 18, 5)
	SMMLA(1, 17, 5)
	SMMLA(3, 19, 5)
	FMUL4S(7, 4, 4)
	SCVTF4S(5, 5)
	FMLA4S(4, 5, 24)
	VLD1.P 64(R5), [V10.B16, V11.B16, V12.B16, V13.B16]
	VLD1.P 16(R9), [V14.S4]
	VMOVI $0, V15.B16
	SMMLA(10, 16, 15)
	SMMLA(12, 18, 15)
	SMMLA(11, 17, 15)
	SMMLA(13, 19, 15)
	FMUL4S(7, 14, 14)
	SCVTF4S(15, 15)
	FMLA4S(14, 15, 25)
	VLD1.P 64(R6), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 16(R10), [V4.S4]
	VMOVI $0, V5.B16
	SMMLA(0, 16, 5)
	SMMLA(2, 18, 5)
	SMMLA(1, 17, 5)
	SMMLA(3, 19, 5)
	FMUL4S(7, 4, 4)
	SCVTF4S(5, 5)
	FMLA4S(4, 5, 26)
	VLD1.P 64(R7), [V10.B16, V11.B16, V12.B16, V13.B16]
	VLD1.P 16(R11), [V14.S4]
	VMOVI $0, V15.B16
	SMMLA(10, 16, 15)
	SMMLA(12, 18, 15)
	SMMLA(11, 17, 15)
	SMMLA(13, 19, 15)
	FMUL4S(7, 14, 14)
	SCVTF4S(15, 15)
	FMLA4S(14, 15, 27)
	VLD1.P 64(R4), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 16(R8), [V4.S4]
	VMOVI $0, V5.B16
	SMMLA(0, 20, 5)
	SMMLA(2, 22, 5)
	SMMLA(1, 21, 5)
	SMMLA(3, 23, 5)
	FMUL4S(6, 4, 4)
	SCVTF4S(5, 5)
	FMLA4S(4, 5, 24)
	VLD1.P 64(R5), [V10.B16, V11.B16, V12.B16, V13.B16]
	VLD1.P 16(R9), [V14.S4]
	VMOVI $0, V15.B16
	SMMLA(10, 20, 15)
	SMMLA(12, 22, 15)
	SMMLA(11, 21, 15)
	SMMLA(13, 23, 15)
	FMUL4S(6, 14, 14)
	SCVTF4S(15, 15)
	FMLA4S(14, 15, 25)
	VLD1.P 64(R6), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 16(R10), [V4.S4]
	VMOVI $0, V5.B16
	SMMLA(0, 20, 5)
	SMMLA(2, 22, 5)
	SMMLA(1, 21, 5)
	SMMLA(3, 23, 5)
	FMUL4S(6, 4, 4)
	SCVTF4S(5, 5)
	FMLA4S(4, 5, 26)
	VLD1.P 64(R7), [V10.B16, V11.B16, V12.B16, V13.B16]
	VLD1.P 16(R11), [V14.S4]
	VMOVI $0, V15.B16
	SMMLA(10, 20, 15)
	SMMLA(12, 22, 15)
	SMMLA(11, 21, 15)
	SMMLA(13, 23, 15)
	FMUL4S(6, 14, 14)
	SCVTF4S(15, 15)
	FMLA4S(14, 15, 27)
	SUBS $2, R12, R12
	BNE mi8
	MOVD out+56(FP), R14
	VST1 [V24.S4, V25.S4, V26.S4, V27.S4], (R14)
	RET
