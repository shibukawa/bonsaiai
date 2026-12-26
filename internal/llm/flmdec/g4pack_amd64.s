#include "textflag.h"

// func bfpBlocksAVX512(dst *byte, src *float32, stride int, n int)
// n blocks of 8 float32 as FastFlowLM's bfp16ebs8 (bfp16_block8 of dequant_mm_Q4_1_bfp16's host,
// bfpBlock8): block b's values at src + 4 stride b, its 9 bytes at dst + 9 b: the largest biased
// exponent e, then each value's two's complement 24-bit mantissa (the implicit bit where its
// exponent is not 0) >> 17 as int8, shifted right by min(e - its exponent, 31).
TEXT ·bfpBlocksAVX512(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ stride+16(FP), BX
	SHLQ $2, BX
	MOVQ n+24(FP), CX
	MOVL $0xFF, AX
	VPBROADCASTD AX, Y10
	MOVL $0x7FFFFF, AX
	VPBROADCASTD AX, Y11
	MOVL $1, AX
	VPBROADCASTD AX, Y12
	MOVL $31, AX
	VPBROADCASTD AX, Y13
	TESTQ CX, CX
	JZ    bfpdone
bfploop:
	VMOVDQU (SI), Y0
	VPSRLD  $23, Y0, Y1
	VPAND   Y10, Y1, Y1        // the exponents
	VEXTRACTI128 $1, Y1, X2
	VPMAXUD X2, X1, X2
	VPSHUFD $0x4E, X2, X3
	VPMAXUD X3, X2, X2
	VPSHUFD $0xB1, X2, X3
	VPMAXUD X3, X2, X2         // every lane the largest
	VMOVD   X2, AX
	MOVB    AX, (DI)
	VPBROADCASTD X2, Y2
	VPAND   Y11, Y0, Y3        // the mantissas
	VPMINUD Y12, Y1, Y4
	VPSLLD  $23, Y4, Y4
	VPOR    Y4, Y3, Y3         // and the implicit bit
	VPSRAD  $31, Y0, Y5
	VPXOR   Y5, Y3, Y3
	VPSUBD  Y5, Y3, Y3         // negated for a negative value
	VPSRAD  $17, Y3, Y3
	VPSLLD  $24, Y3, Y3
	VPSRAD  $24, Y3, Y3        // as int8
	VPSUBD  Y1, Y2, Y6
	VPMINUD Y13, Y6, Y6
	VPSRAVD Y6, Y3, Y3
	VPMOVDB Y3, 1(DI)
	ADDQ BX, SI
	ADDQ $9, DI
	DECQ CX
	JNZ  bfploop
bfpdone:
	VZEROUPPER
	RET

// func bfpBlocksBF16AVX512(dst *byte, a, b *uint16, stride int, n int)
// bfpBlocksAVX512 of bf16 values (stride in values): a's, or with b not nil the products a b
// (in float32, as the f32 path's).
TEXT ·bfpBlocksBF16AVX512(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ stride+24(FP), BX
	SHLQ $1, BX
	MOVQ n+32(FP), CX
	MOVL $0xFF, AX
	VPBROADCASTD AX, Y10
	MOVL $0x7FFFFF, AX
	VPBROADCASTD AX, Y11
	MOVL $1, AX
	VPBROADCASTD AX, Y12
	MOVL $31, AX
	VPBROADCASTD AX, Y13
	TESTQ CX, CX
	JZ    bf16done
bf16loop:
	VPMOVZXWD (SI), Y0
	VPSLLD    $16, Y0, Y0
	TESTQ DX, DX
	JZ    bf16one
	VPMOVZXWD (DX), Y7
	VPSLLD    $16, Y7, Y7
	VMULPS    Y7, Y0, Y0
	ADDQ BX, DX
bf16one:
	VPSRLD  $23, Y0, Y1
	VPAND   Y10, Y1, Y1
	VEXTRACTI128 $1, Y1, X2
	VPMAXUD X2, X1, X2
	VPSHUFD $0x4E, X2, X3
	VPMAXUD X3, X2, X2
	VPSHUFD $0xB1, X2, X3
	VPMAXUD X3, X2, X2
	VMOVD   X2, AX
	MOVB    AX, (DI)
	VPBROADCASTD X2, Y2
	VPAND   Y11, Y0, Y3
	VPMINUD Y12, Y1, Y4
	VPSLLD  $23, Y4, Y4
	VPOR    Y4, Y3, Y3
	VPSRAD  $31, Y0, Y5
	VPXOR   Y5, Y3, Y3
	VPSUBD  Y5, Y3, Y3
	VPSRAD  $17, Y3, Y3
	VPSLLD  $24, Y3, Y3
	VPSRAD  $24, Y3, Y3
	VPSUBD  Y1, Y2, Y6
	VPMINUD Y13, Y6, Y6
	VPSRAVD Y6, Y3, Y3
	VPMOVDB Y3, 1(DI)
	ADDQ BX, SI
	ADDQ $9, DI
	DECQ CX
	JNZ  bf16loop
bf16done:
	VZEROUPPER
	RET
