#include "textflag.h"

// NEON instructions Go's assembler does not know: d, n and m are vector register numbers.
#define SDOT(m, n, d) WORD $(0x4E809400 | (m)<<16 | (n)<<5 | (d))   // d.4S += n.16B · m.16B by 4
#define SCVTF4S(n, d) WORD $(0x4E21D800 | (n)<<5 | (d))             // .4S int32 to float32
#define FMLAE(m, n, d) WORD $(0x4F801000 | (m)<<16 | (n)<<5 | (d))  // d.4S += n.4S * m.S[0]
#define FADDP4S(m, n, d) WORD $(0x6E20D400 | (m)<<16 | (n)<<5 | (d)) // pairwise
#define FADD4S(m, n, d) WORD $(0x4E20D400 | (m)<<16 | (n)<<5 | (d))
#define MUL16B(m, n, d) WORD $(0x4E209C00 | (m)<<16 | (n)<<5 | (d)) // d.16B = n.16B * m.16B
#define ZIP1D(m, n, d) WORD $(0x4EC03800 | (m)<<16 | (n)<<5 | (d))  // d = n.D[0], m.D[0]
#define ZIP2D(m, n, d) WORD $(0x4EC07800 | (m)<<16 | (n)<<5 | (d))  // d = n.D[1], m.D[1]
#define CMTST16B(m, n, d) WORD $(0x4E208C00 | (m)<<16 | (n)<<5 | (d)) // d = (n & m) != 0 ? 0xff : 0
#define FCVTSH(n, d) WORD $(0x1EE24000 | (n)<<5 | (d))              // Sd = float32(Hn)

// One block of 32 of a super block: R7 its low bits (8 bytes), R8 the sub blocks' k (a byte),
// R2 the vector's 32 int8, R3 its scale; F20 the super block's d. V2 and V3 the codes of the
// block's positions 0-7, 16-23 and 8-15, 24-31 (the first and the second sub block) on entry
// to LEVELS; V30 top, V31 3s.
#define LOW \
	VLD1.P 8(R7), [V0.B8] \
	VUSHR $4, V0.B8, V1.B8 \
	VMOV V1.D[0], V0.D[1] \
	VAND V31.B16, V0.B16, V2.B16 \
	VUSHR $2, V0.B16, V3.B16 \
	VAND V31.B16, V3.B16, V3.B16

#define LEVELS \
	VADD V2.B16, V2.B16, V2.B16 \
	VADD V3.B16, V3.B16, V3.B16 \
	VSUB V30.B16, V2.B16, V2.B16 \
	VSUB V30.B16, V3.B16, V3.B16 \
	MOVBU.P 1(R8), R10 \
	AND $15, R10, R11 \
	LSR $4, R10, R12 \
	VDUP R11, V4.B16 \
	VDUP R12, V5.B16 \
	MUL16B(4, 2, 2) \
	MUL16B(5, 3, 3) \
	VLD1.P 32(R2), [V6.B16, V7.B16] \
	ZIP1D(7, 6, 16) \
	ZIP2D(7, 6, 17) \
	VMOVI $0, V18.B16 \
	SDOT(16, 2, 18) \
	SDOT(17, 3, 18) \
	SCVTF4S(18, 18) \
	FMOVS.P 4(R3), F19 \
	FMULS F20, F19, F19 \
	FMLAE(19, 18, 8)

// func dotQ2NEON(row *byte, q *int8, s *float32, nsb int) float32
// A row of nsb super blocks of 74 bytes (64 of codes, 8 of k, d) with the vector q, s.
TEXT ·dotQ2NEON(SB), NOSPLIT, $0-36
	MOVD row+0(FP), R0
	MOVD q+8(FP), R2
	MOVD s+16(FP), R3
	MOVD nsb+24(FP), R4
	VMOVI $3, V30.B16
	VMOVI $3, V31.B16
	VMOVI $0, V8.B16
sb2:
	MOVHU 72(R0), R6
	FMOVS R6, F20
	FCVTSH(20, 20)
	MOVD R0, R7
	ADD $64, R0, R8
	MOVD $8, R9
blk2:
	LOW
	LEVELS
	SUBS $1, R9, R9
	BNE blk2
	ADD $74, R0, R0
	SUBS $1, R4, R4
	BNE sb2
	FADDP4S(8, 8, 8)
	FADDP4S(8, 8, 8)
	FMOVS F8, ret+32(FP)
	RET

// func dotQ3NEON(row *byte, q *int8, s *float32, nsb int, tab *byte) float32
// A row of nsb super blocks of 106 bytes (64 of the codes' low bits, 32 of their high bits, 8 of
// k, d) with the vector q, s. tab: the picks of the high bits' bytes of the first and the second
// sub block's positions (0 ×8, 2 ×8; 1 ×8, 3 ×8) and each position's bit (1, 2, … 128 twice).
TEXT ·dotQ3NEON(SB), NOSPLIT, $0-44
	MOVD row+0(FP), R0
	MOVD q+8(FP), R2
	MOVD s+16(FP), R3
	MOVD nsb+24(FP), R4
	MOVD tab+32(FP), R5
	VLD1 (R5), [V27.B16, V28.B16, V29.B16]
	VMOVI $7, V30.B16
	VMOVI $3, V31.B16
	VMOVI $4, V26.B16
	VMOVI $0, V8.B16
sb3:
	MOVHU 104(R0), R6
	FMOVS R6, F20
	FCVTSH(20, 20)
	MOVD R0, R7
	ADD $64, R0, R13
	ADD $96, R0, R8
	MOVD $8, R9
blk3:
	LOW
	MOVWU.P 4(R13), R14
	VMOV R14, V9.S[0]
	VTBL V27.B16, [V9.B16], V10.B16
	VTBL V28.B16, [V9.B16], V11.B16
	CMTST16B(29, 10, 10)
	CMTST16B(29, 11, 11)
	VAND V26.B16, V10.B16, V10.B16
	VAND V26.B16, V11.B16, V11.B16
	VORR V10.B16, V2.B16, V2.B16
	VORR V11.B16, V3.B16, V3.B16
	LEVELS
	SUBS $1, R9, R9
	BNE blk3
	ADD $106, R0, R0
	SUBS $1, R4, R4
	BNE sb3
	FADDP4S(8, 8, 8)
	FADDP4S(8, 8, 8)
	FMOVS F8, ret+40(FP)
	RET
