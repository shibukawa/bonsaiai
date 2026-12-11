#include "textflag.h"

// func packRowAVX512(dst *byte, src *uint16, n int)
// One row of bf16 (16 n values) as the acc16 matmul's bfp16 x: per 8 values a 9-byte block (the
// largest biased exponent e, then the mantissas round(v 2^(133 - e)) to even, saturated to int8; all
// zeros where e < 6), block kt at dst + 72 kt (pack16 of FastFlowLM's qwen3_5vl_acc16.hpp).
TEXT ·packRowAVX512(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	MOVL $0xFF, AX
	VPBROADCASTD AX, Z20
	MOVL $6, AX
	VPBROADCASTD AX, Z21
	MOVL $260, AX
	VPBROADCASTD AX, Z22
	TESTQ CX, CX
	JZ    packdone
packloop:
	VPMOVZXWD (SI), Z0
	VPSLLD    $16, Z0, Z0
	VPSRLD    $23, Z0, Z1
	VPANDD    Z20, Z1, Z1
	VPSHUFD   $0xB1, Z1, Z2
	VPMAXUD   Z2, Z1, Z1
	VPSHUFD   $0x4E, Z1, Z2
	VPMAXUD   Z2, Z1, Z1
	VSHUFI32X4 $0xB1, Z1, Z1, Z2
	VPMAXUD   Z2, Z1, Z1
	VPCMPUD   $5, Z21, Z1, K1
	VPSUBD    Z1, Z22, Z3
	VPSLLD    $23, Z3, Z3
	VMULPS    Z3, Z0, Z4
	VCVTPS2DQ Z4, Z5
	VPMOVSDB.Z Z5, K1, X6
	VMOVDQU32.Z Z1, K1, Z7
	VMOVD     X7, AX
	MOVB      AX, (DI)
	VEXTRACTI32X8 $1, Z7, Y8
	VMOVD     X8, AX
	MOVB      AX, 72(DI)
	VMOVQ     X6, R8
	MOVQ      R8, 1(DI)
	VPEXTRQ   $1, X6, R9
	MOVQ      R9, 73(DI)
	ADDQ      $32, SI
	ADDQ      $144, DI
	DECQ      CX
	JNZ       packloop
packdone:
	VZEROUPPER
	RET
