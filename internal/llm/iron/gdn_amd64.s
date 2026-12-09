#include "textflag.h"

// func gdnBlockAVX2(blk, k, q, v *float32, rows int, decay, beta float32, y *float32)
//
// gdnBlockGo on AVX2 and FMA: blk is rows x 16 float32, each row two YMM registers. Pass one
// decays each row and sums k[r] row into kv (Y2, Y3); pass two adds k[r] d (d = beta (v - kv))
// to each row and sums q[r] row into y (Y4, Y5).
TEXT ·gdnBlockAVX2(SB), NOSPLIT, $0-56
	MOVQ blk+0(FP), DI
	MOVQ k+8(FP), SI
	MOVQ q+16(FP), DX
	MOVQ v+24(FP), R8
	MOVQ rows+32(FP), CX
	VBROADCASTSS decay+40(FP), Y14
	VBROADCASTSS beta+44(FP), Y15
	MOVQ y+48(FP), R9
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	MOVQ DI, R10
	MOVQ SI, R11
	MOVQ CX, R12
pass1:
	VMULPS (R10), Y14, Y0
	VMULPS 32(R10), Y14, Y1
	VMOVUPS Y0, (R10)
	VMOVUPS Y1, 32(R10)
	VBROADCASTSS (R11), Y6
	VFMADD231PS Y6, Y0, Y2
	VFMADD231PS Y6, Y1, Y3
	ADDQ $64, R10
	ADDQ $4, R11
	DECQ R12
	JNZ  pass1
	// d = beta (v - kv)
	VMOVUPS (R8), Y8
	VMOVUPS 32(R8), Y9
	VSUBPS Y2, Y8, Y8
	VSUBPS Y3, Y9, Y9
	VMULPS Y15, Y8, Y8
	VMULPS Y15, Y9, Y9
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
pass2:
	VBROADCASTSS (SI), Y6
	VBROADCASTSS (DX), Y7
	VMOVUPS (DI), Y0
	VMOVUPS 32(DI), Y1
	VFMADD231PS Y6, Y8, Y0
	VFMADD231PS Y6, Y9, Y1
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	VFMADD231PS Y7, Y0, Y4
	VFMADD231PS Y7, Y1, Y5
	ADDQ $64, DI
	ADDQ $4, SI
	ADDQ $4, DX
	DECQ CX
	JNZ  pass2
	VMOVUPS Y4, (R9)
	VMOVUPS Y5, 32(R9)
	VZEROUPPER
	RET
