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

// func dotAVX2(a, b *float32, n int) float32
//
// sum a b, n a multiple of 32: four accumulators of 8 (the sums' order differs from a loop's: the
// callers' norms and gates take that).
TEXT ·dotAVX2(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ b+8(FP), DX
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
dotloop:
	VMOVUPS (SI), Y4
	VMOVUPS 32(SI), Y5
	VMOVUPS 64(SI), Y6
	VMOVUPS 96(SI), Y7
	VFMADD231PS (DX), Y4, Y0
	VFMADD231PS 32(DX), Y5, Y1
	VFMADD231PS 64(DX), Y6, Y2
	VFMADD231PS 96(DX), Y7, Y3
	ADDQ $128, SI
	ADDQ $128, DX
	SUBQ $32, CX
	JNZ  dotloop
	VADDPS Y1, Y0, Y0
	VADDPS Y3, Y2, Y2
	VADDPS Y2, Y0, Y0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VMOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// func mulScaleAVX2(dst, a, b *float32, r float32, n int)
//
// dst = a b r by element, n a multiple of 8.
TEXT ·mulScaleAVX2(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	VBROADCASTSS r+24(FP), Y15
	MOVQ n+32(FP), CX
msloop:
	VMOVUPS (SI), Y0
	VMULPS (DX), Y0, Y0
	VMULPS Y15, Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, DX
	SUBQ $8, CX
	JNZ  msloop
	VZEROUPPER
	RET

// func dotBF16AVX512(a, b *uint16, n int) float32
//
// The sum of a b of n (a multiple of 64) bf16 values, by VDPBF16PS (AVX512-BF16: 32 products a
// register, summed in float32). 256 values a step into 8 sums (the instruction's sum is a chain
// of some 6 cycles: one or two sums were that slow), then 64 a step into two. The assembler has
// no name for the instruction: EVEX.512.F3.0F38.W0 52 /r.
TEXT ·dotBF16AVX512(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ b+8(FP), DI
	MOVQ n+16(FP), CX
	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3
	VPXORD Z4, Z4, Z4
	VPXORD Z5, Z5, Z5
	VPXORD Z6, Z6, Z6
	VPXORD Z7, Z7, Z7
	CMPQ CX, $256
	JLT  dotbftail
dotbf8:
	VMOVDQU32 (SI), Z8
	VMOVDQU32 64(SI), Z9
	VMOVDQU32 128(SI), Z10
	VMOVDQU32 192(SI), Z11
	VMOVDQU32 256(SI), Z12
	VMOVDQU32 320(SI), Z13
	VMOVDQU32 384(SI), Z14
	VMOVDQU32 448(SI), Z15
	BYTE $0x62; BYTE $0xF2; BYTE $0x3E; BYTE $0x48; BYTE $0x52; BYTE $0x07 // VDPBF16PS (DI), Z8, Z0
	BYTE $0x62; BYTE $0xF2; BYTE $0x36; BYTE $0x48; BYTE $0x52; BYTE $0x4F; BYTE $0x01 // VDPBF16PS 64(DI), Z9, Z1
	BYTE $0x62; BYTE $0xF2; BYTE $0x2E; BYTE $0x48; BYTE $0x52; BYTE $0x57; BYTE $0x02 // VDPBF16PS 128(DI), Z10, Z2
	BYTE $0x62; BYTE $0xF2; BYTE $0x26; BYTE $0x48; BYTE $0x52; BYTE $0x5F; BYTE $0x03 // VDPBF16PS 192(DI), Z11, Z3
	BYTE $0x62; BYTE $0xF2; BYTE $0x1E; BYTE $0x48; BYTE $0x52; BYTE $0x67; BYTE $0x04 // VDPBF16PS 256(DI), Z12, Z4
	BYTE $0x62; BYTE $0xF2; BYTE $0x16; BYTE $0x48; BYTE $0x52; BYTE $0x6F; BYTE $0x05 // VDPBF16PS 320(DI), Z13, Z5
	BYTE $0x62; BYTE $0xF2; BYTE $0x0E; BYTE $0x48; BYTE $0x52; BYTE $0x77; BYTE $0x06 // VDPBF16PS 384(DI), Z14, Z6
	BYTE $0x62; BYTE $0xF2; BYTE $0x06; BYTE $0x48; BYTE $0x52; BYTE $0x7F; BYTE $0x07 // VDPBF16PS 448(DI), Z15, Z7
	ADDQ $512, SI
	ADDQ $512, DI
	SUBQ $256, CX
	CMPQ CX, $256
	JGE  dotbf8
dotbftail:
	TESTQ CX, CX
	JZ   dotbfsum
dotbf2:
	VMOVDQU32 (SI), Z8
	VMOVDQU32 64(SI), Z9
	BYTE $0x62; BYTE $0xF2; BYTE $0x3E; BYTE $0x48; BYTE $0x52; BYTE $0x07 // VDPBF16PS (DI), Z8, Z0
	BYTE $0x62; BYTE $0xF2; BYTE $0x36; BYTE $0x48; BYTE $0x52; BYTE $0x4F; BYTE $0x01 // VDPBF16PS 64(DI), Z9, Z1
	ADDQ $128, SI
	ADDQ $128, DI
	SUBQ $64, CX
	JNZ  dotbf2
dotbfsum:
	VADDPS Z1, Z0, Z0
	VADDPS Z3, Z2, Z2
	VADDPS Z5, Z4, Z4
	VADDPS Z7, Z6, Z6
	VADDPS Z2, Z0, Z0
	VADDPS Z6, Z4, Z4
	VADDPS Z4, Z0, Z0
	VEXTRACTF64X4 $1, Z0, Y1
	VADDPS Y1, Y0, Y0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	MOVSS X0, ret+24(FP)
	VZEROUPPER
	RET

// func axpyBF16AVX2(dst *float32, a float32, x *uint16, n int)
//
// dst += a x of n (a multiple of 16) bf16 values x: each widened to its float32 (its bits the
// high half).
TEXT ·axpyBF16AVX2(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	VBROADCASTSS a+8(FP), Y15
	MOVQ x+16(FP), SI
	MOVQ n+24(FP), CX
axpybf:
	VPMOVZXWD (SI), Y0
	VPMOVZXWD 16(SI), Y1
	VPSLLD $16, Y0, Y0
	VPSLLD $16, Y1, Y1
	VMOVUPS (DI), Y2
	VMOVUPS 32(DI), Y3
	VFMADD231PS Y15, Y0, Y2
	VFMADD231PS Y15, Y1, Y3
	VMOVUPS Y2, (DI)
	VMOVUPS Y3, 32(DI)
	ADDQ $32, SI
	ADDQ $64, DI
	SUBQ $16, CX
	JNZ  axpybf
	VZEROUPPER
	RET

// func scanRowAVX2(S, B, C *float32, n int, dA, dx float32) float32
//
// A Mamba-2 state row: S = S dA + dx B, then the sum of S C; n a multiple of 16.
TEXT ·scanRowAVX2(SB), NOSPLIT, $0-44
	MOVQ S+0(FP), DI
	MOVQ B+8(FP), SI
	MOVQ C+16(FP), DX
	MOVQ n+24(FP), CX
	VBROADCASTSS dA+32(FP), Y14
	VBROADCASTSS dx+36(FP), Y15
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
scanloop:
	VMULPS (DI), Y14, Y2
	VMULPS 32(DI), Y14, Y3
	VFMADD231PS (SI), Y15, Y2
	VFMADD231PS 32(SI), Y15, Y3
	VMOVUPS Y2, (DI)
	VMOVUPS Y3, 32(DI)
	VFMADD231PS (DX), Y2, Y0
	VFMADD231PS 32(DX), Y3, Y1
	ADDQ $64, DI
	ADDQ $64, SI
	ADDQ $64, DX
	SUBQ $16, CX
	JNZ  scanloop
	VADDPS Y1, Y0, Y0
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	VZEROUPPER
	MOVSS X0, ret+40(FP)
	RET
