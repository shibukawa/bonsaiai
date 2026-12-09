#include "textflag.h"

// func packBF16AVX2(dst *uint16, src *float32, n int)
//
// n (a multiple of 16) float32 rounded to bf16: u += 0x7FFF + ((u >> 16) & 1), then u >> 16, the
// 16 results of two registers packed (VPACKUSDW keeps each register's halves apart: VPERMQ puts
// them in order).
TEXT ·packBF16AVX2(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VPCMPEQD Y15, Y15, Y15
	VPSRLD $31, Y15, Y14 // 1
	VPSRLD $17, Y15, Y13 // 0x7FFF
packloop:
	VMOVDQU (SI), Y0
	VMOVDQU 32(SI), Y1
	VPSRLD $16, Y0, Y2
	VPSRLD $16, Y1, Y3
	VPAND  Y14, Y2, Y2
	VPAND  Y14, Y3, Y3
	VPADDD Y13, Y2, Y2
	VPADDD Y13, Y3, Y3
	VPADDD Y2, Y0, Y0
	VPADDD Y3, Y1, Y1
	VPSRLD $16, Y0, Y0
	VPSRLD $16, Y1, Y1
	VPACKUSDW Y1, Y0, Y0
	VPERMQ $0xD8, Y0, Y0
	VMOVDQU Y0, (DI)
	ADDQ $64, SI
	ADDQ $32, DI
	SUBQ $16, CX
	JNZ  packloop
	VZEROUPPER
	RET

// func mulAddAVX2(dst, a, b *float32, n int)
//
// dst += a b by element, n a multiple of 8.
TEXT ·mulAddAVX2(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
maloop:
	VMOVUPS (SI), Y0
	VMOVUPS (DI), Y1
	VFMADD231PS (DX), Y0, Y1
	VMOVUPS Y1, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, DX
	SUBQ $8, CX
	JNZ  maloop
	VZEROUPPER
	RET
