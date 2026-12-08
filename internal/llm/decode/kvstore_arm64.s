#include "textflag.h"

// NEON instructions Go's assembler does not know, encoded by hand: d, n and m are vector
// register numbers.
#define SXTL8(n, d) WORD $(0x0F08A400 | (n)<<5 | (d))   // the low .8B to .8H, signed
#define SXTL8H(n, d) WORD $(0x4F08A400 | (n)<<5 | (d))  // the high .8B (of .16B) to .8H
#define SXTL16(n, d) WORD $(0x0F10A400 | (n)<<5 | (d))  // the low .4H to .4S, signed
#define SXTL16H(n, d) WORD $(0x4F10A400 | (n)<<5 | (d)) // the high .4H to .4S
#define SCVTF(n, d) WORD $(0x4E21D800 | (n)<<5 | (d))   // .4S
#define FMUL(m, n, d) WORD $(0x6E20DC00 | (m)<<16 | (n)<<5 | (d)) // .4S
#define FCVTN(n, d) WORD $(0x0E216800 | (n)<<5 | (d))   // .4S to the low .4H, to nearest even
#define FCVTN2(n, d) WORD $(0x4E216800 | (n)<<5 | (d))  // .4S to the high .4H
#define FCVTL(n, d) WORD $(0x0E217800 | (n)<<5 | (d))   // the low .4H to .4S
#define SHL4(n, d) WORD $(0x4F0C5400 | (n)<<5 | (d))    // .16B << 4
#define SSHR4(n, d) WORD $(0x4F0C0400 | (n)<<5 | (d))   // .16B >> 4, signed

// The 32 int16 values in V2-V5 times the scale in V31 (.4S), as fp16, stored at R0.
#define SCALE32 \
	SXTL16(2, 16) \
	SXTL16H(2, 17) \
	SXTL16(3, 18) \
	SXTL16H(3, 19) \
	SXTL16(4, 20) \
	SXTL16H(4, 21) \
	SXTL16(5, 22) \
	SXTL16H(5, 23) \
	SCVTF(16, 16) \
	SCVTF(17, 17) \
	SCVTF(18, 18) \
	SCVTF(19, 19) \
	SCVTF(20, 20) \
	SCVTF(21, 21) \
	SCVTF(22, 22) \
	SCVTF(23, 23) \
	FMUL(31, 16, 16) \
	FMUL(31, 17, 17) \
	FMUL(31, 18, 18) \
	FMUL(31, 19, 19) \
	FMUL(31, 20, 20) \
	FMUL(31, 21, 21) \
	FMUL(31, 22, 22) \
	FMUL(31, 23, 23) \
	FCVTN(16, 24) \
	FCVTN2(17, 24) \
	FCVTN(18, 25) \
	FCVTN2(19, 25) \
	FCVTN(20, 26) \
	FCVTN2(21, 26) \
	FCVTN(22, 27) \
	FCVTN2(23, 27) \
	VST1.P [V24.B16, V25.B16, V26.B16, V27.B16], 64(R0)

// The group's fp16 scale at R1 into V31 as 4 floats, R1 past it.
#define SCALE \
	MOVHU.P 2(R1), R3 \
	VDUP R3, V31.H8 \
	FCVTL(31, 31)

// func decodeI8Asm(dst, src *byte, groups int)
TEXT ·decodeI8Asm(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD groups+16(FP), R2
	CBZ R2, done8
group8:
	SCALE
	VLD1.P 32(R1), [V0.B16, V1.B16]
	SXTL8(0, 2)
	SXTL8H(0, 3)
	SXTL8(1, 4)
	SXTL8H(1, 5)
	SCALE32
	SUBS $1, R2, R2
	BNE group8
done8:
	RET

// func decodeI4Asm(dst, src *byte, groups int)
TEXT ·decodeI4Asm(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD groups+16(FP), R2
	CBZ R2, done4
group4:
	SCALE
	VLD1.P 16(R1), [V0.B16]
	SHL4(0, 1)
	SSHR4(1, 1)
	SSHR4(0, 0)
	SXTL8(1, 2)
	SXTL8H(1, 3)
	SXTL8(0, 4)
	SXTL8H(0, 5)
	SCALE32
	SUBS $1, R2, R2
	BNE group4
done4:
	RET
