#include "textflag.h"

// The SME instructions are WORDs (the Go assembler has no SME); their encodings are clang's
// (-march=armv9-a+sme). The kernel takes 512-bit streaming vectors (haveSME checks it): a VL is
// 16 float32, a tile 16×16, ZA four of them.

// func smeTileASM(a, b *float32, k int, out *float32)
//
// out[r*32+v] = Σ_i a[i*32+r] * b[i*32+v] for r, v < 32, k > 0: za0 rows 0-15 by vectors 0-15,
// za1 rows 0-15 by 16-31, za2 rows 16-31 by 0-15, za3 rows 16-31 by 16-31. Streaming mode is on
// only in here (NEON's instructions are not allowed in it on the M4, which lacks FA64).
TEXT ·smeTileASM(SB), NOSPLIT, $0-32
	MOVD	a+0(FP), R0
	MOVD	b+8(FP), R1
	MOVD	k+16(FP), R2
	MOVD	out+24(FP), R3
	WORD	$0xd503477f // smstart
	WORD	$0x2598e3e0 // ptrue p0.s
	WORD	$0xc00800ff // zero {za}

loop:
	WORD	$0xa540a000 // ld1w {z0.s}, p0/z, [x0]
	WORD	$0xa541a001 // ld1w {z1.s}, p0/z, [x0, #1, mul vl]
	WORD	$0xa540a022 // ld1w {z2.s}, p0/z, [x1]
	WORD	$0xa541a023 // ld1w {z3.s}, p0/z, [x1, #1, mul vl]
	WORD	$0x80820000 // fmopa za0.s, p0/m, p0/m, z0.s, z2.s
	WORD	$0x80830001 // fmopa za1.s, p0/m, p0/m, z0.s, z3.s
	WORD	$0x80820022 // fmopa za2.s, p0/m, p0/m, z1.s, z2.s
	WORD	$0x80830023 // fmopa za3.s, p0/m, p0/m, z1.s, z3.s
	ADD	$128, R0
	ADD	$128, R1
	SUBS	$1, R2
	BNE	loop

	// row i of za0 and za1 to out[i*32:], of za2 and za3 to out[(16+i)*32:]
	ADD	$64, R3, R4
	ADD	$2048, R3, R5
	ADD	$2112, R3, R6
	MOVD	$0, R12

store:
	WORD	$0xe0bf0060 // st1w {za0h.s[w12, 0]}, p0, [x3]
	WORD	$0xe0bf0084 // st1w {za1h.s[w12, 0]}, p0, [x4]
	WORD	$0xe0bf00a8 // st1w {za2h.s[w12, 0]}, p0, [x5]
	WORD	$0xe0bf00cc // st1w {za3h.s[w12, 0]}, p0, [x6]
	ADD	$128, R3
	ADD	$128, R4
	ADD	$128, R5
	ADD	$128, R6
	ADD	$1, R12
	CMP	$16, R12
	BNE	store

	WORD	$0xd503467f // smstop
	RET
