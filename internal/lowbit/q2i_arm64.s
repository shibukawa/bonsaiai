#include "textflag.h"

// q2i's dot products (q2i.go), a row's super blocks of 74 bytes: 32 groups (uint16: the pattern's
// index, 9 bits, and 7 signs), 8 bytes of k, d. NEON instructions Go's assembler does not know:
// d, n and m are vector register numbers.
#define SDOT(m, n, d) WORD $(0x4E809400 | (m)<<16 | (n)<<5 | (d))
#define SCVTF4S(n, d) WORD $(0x4E21D800 | (n)<<5 | (d))
#define FADDP4S(m, n, d) WORD $(0x6E20D400 | (m)<<16 | (n)<<5 | (d))
#define FADD4S(m, n, d) WORD $(0x4E20D400 | (m)<<16 | (n)<<5 | (d))
#define MUL16B(m, n, d) WORD $(0x4E209C00 | (m)<<16 | (n)<<5 | (d))
#define ZIP1B(m, n, d) WORD $(0x4E003800 | (m)<<16 | (n)<<5 | (d))
#define FCVTSH(n, d) WORD $(0x1EE24000 | (n)<<5 | (d))
#define FMULE0(m, n, d) WORD $(0x4F809000 | (m)<<16 | (n)<<5 | (d))
#define FMLAEI(m, n, d, i) WORD $(0x4F801000 | ((i)&1)<<21 | ((i)>>1)<<11 | (m)<<16 | (n)<<5 | (d))

// GROUP0(R, FV, FM) and GROUP1(R, V, M): the group whose code is in R into the low (a whole
// register's load: no wait for the register's last value) and the high half of V (its
// magnitudes) and of M (its signs' masks); R8 the patterns, R9 the masks.
#define GROUP0(R, FV, FM) \
	AND $511, R, R14 \
	ADD R14<<3, R8, R14 \
	FMOVD (R14), FV \
	LSR $9, R, R15 \
	ADD R15<<3, R9, R15 \
	FMOVD (R15), FM

#define GROUP1(R, V, M) \
	AND $511, R, R14 \
	ADD R14<<3, R8, R14 \
	VLD1 (R14), V.D[1] \
	LSR $9, R, R15 \
	ADD R15<<3, R9, R15 \
	VLD1 (R15), M.D[1]

// GBLOCK(off, s, i, acc): block of the groups at R0+off: its 32 values times their k (V4, V5: the
// picks V11 and V12 of V10, the sub blocks' k interleaved), their dot product with the vector's
// 32 int8 (R2) added to ACC times lane I of S.
#define GBLOCK(off, s, i, acc) \
	MOVHU (off+0)(R0), R10 \
	MOVHU (off+2)(R0), R11 \
	MOVHU (off+4)(R0), R12 \
	MOVHU (off+6)(R0), R13 \
	GROUP0(R10, F0, F2) \
	GROUP1(R11, V0, V2) \
	GROUP0(R12, F1, F3) \
	GROUP1(R13, V1, V3) \
	VEOR V2.B16, V0.B16, V0.B16 \
	VEOR V3.B16, V1.B16, V1.B16 \
	VSUB V2.B16, V0.B16, V0.B16 \
	VSUB V3.B16, V1.B16, V1.B16 \
	VTBL V11.B16, [V10.B16], V4.B16 \
	VTBL V12.B16, [V10.B16], V5.B16 \
	VADD V28.B16, V11.B16, V11.B16 \
	VADD V28.B16, V12.B16, V12.B16 \
	MUL16B(4, 0, 0) \
	MUL16B(5, 1, 1) \
	VLD1.P 32(R2), [V16.B16, V17.B16] \
	VMOVI $0, V18.B16 \
	SDOT(16, 0, 18) \
	SDOT(17, 1, 18) \
	SCVTF4S(18, 18) \
	FMLAEI(s, 18, acc, i)

// func rowsQ2INEON(rows *byte, q *int8, s *float32, nsb, n int, out *float32, grid, signs *int8)
TEXT ·rowsQ2INEON(SB), NOSPLIT, $0-64
	MOVD rows+0(FP), R0
	MOVD q+8(FP), R1
	MOVD s+16(FP), R3
	MOVD nsb+24(FP), R5
	MOVD n+32(FP), R6
	MOVD out+40(FP), R7
	MOVD grid+48(FP), R8
	MOVD signs+56(FP), R9
	VMOVI $2, V28.B16
	VMOVI $15, V27.B16
	VMOVI $1, V26.B16
rowi:
	MOVD R1, R2
	MOVD R3, R4
	MOVD R5, R16
	VMOVI $0, V20.B16
	VMOVI $0, V24.B16
sbi:
	MOVHU 72(R0), R17
	FMOVS R17, F19
	FCVTSH(19, 19)
	VLD1.P 32(R4), [V6.S4, V7.S4]
	FMULE0(19, 6, 6)
	FMULE0(19, 7, 7)
	MOVD 64(R0), R17
	VMOV R17, V9.D[0]
	VAND V27.B16, V9.B16, V13.B16
	VUSHR $4, V9.B16, V14.B16
	ZIP1B(14, 13, 10)
	VMOVI $0, V11.B16
	VMOVI $1, V12.B16
	GBLOCK(0, 6, 0, 20)
	GBLOCK(8, 6, 1, 24)
	GBLOCK(16, 6, 2, 20)
	GBLOCK(24, 6, 3, 24)
	GBLOCK(32, 7, 0, 20)
	GBLOCK(40, 7, 1, 24)
	GBLOCK(48, 7, 2, 20)
	GBLOCK(56, 7, 3, 24)
	ADD $74, R0, R0
	SUBS $1, R16, R16
	BNE sbi
	FADD4S(24, 20, 20)
	FADDP4S(20, 20, 20)
	FADDP4S(20, 20, 20)
	FMOVS.P F20, 4(R7)
	SUBS $1, R6, R6
	BNE rowi
	RET

// Four vectors at once (rows4Q2INEON): a block's groups unpacked once, its dot products with each
// vector. R1-R4 the vectors' int8, R5-R8 their scales, R11 the patterns, R12 the masks, R24 the
// row; V12-V15 four blocks' scales times d of each vector, V21-V24 the vectors' sums.
#define GROUP0B(R, FV, FM) \
	AND $511, R, R17 \
	ADD R17<<3, R11, R17 \
	FMOVD (R17), FV \
	LSR $9, R, R19 \
	ADD R19<<3, R12, R19 \
	FMOVD (R19), FM

#define GROUP1B(R, V, M) \
	AND $511, R, R17 \
	ADD R17<<3, R11, R17 \
	VLD1 (R17), V.D[1] \
	LSR $9, R, R19 \
	ADD R19<<3, R12, R19 \
	VLD1 (R19), M.D[1]

#define DOTV(RQ, s, acc, lane) \
	VLD1.P 32(RQ), [V19.B16, V20.B16] \
	VMOVI $0, V18.B16 \
	SDOT(19, 0, 18) \
	SDOT(20, 1, 18) \
	SCVTF4S(18, 18) \
	FMLAEI(s, 18, acc, lane)

#define GBLOCK4(off, lane) \
	MOVHU (off+0)(R0), R13 \
	MOVHU (off+2)(R0), R14 \
	MOVHU (off+4)(R0), R15 \
	MOVHU (off+6)(R0), R16 \
	GROUP0B(R13, F0, F2) \
	GROUP1B(R14, V0, V2) \
	GROUP0B(R15, F1, F3) \
	GROUP1B(R16, V1, V3) \
	VEOR V2.B16, V0.B16, V0.B16 \
	VEOR V3.B16, V1.B16, V1.B16 \
	VSUB V2.B16, V0.B16, V0.B16 \
	VSUB V3.B16, V1.B16, V1.B16 \
	VTBL V8.B16, [V10.B16], V4.B16 \
	VTBL V9.B16, [V10.B16], V5.B16 \
	VADD V28.B16, V8.B16, V8.B16 \
	VADD V28.B16, V9.B16, V9.B16 \
	MUL16B(4, 0, 0) \
	MUL16B(5, 1, 1) \
	DOTV(R1, 12, 21, lane) \
	DOTV(R2, 13, 22, lane) \
	DOTV(R3, 14, 23, lane) \
	DOTV(R4, 15, 24, lane)

#define SCALESQ \
	VLD1.P 16(R5), [V12.S4] \
	VLD1.P 16(R6), [V13.S4] \
	VLD1.P 16(R7), [V14.S4] \
	VLD1.P 16(R8), [V15.S4] \
	FMULE0(17, 12, 12) \
	FMULE0(17, 13, 13) \
	FMULE0(17, 14, 14) \
	FMULE0(17, 15, 15)

// STORE(i, F): vector i's sum F to its output's row R24.
#define STOREQ(i, F) \
	MOVD out+40(FP), R25 \
	MOVD (i*8)(R25), R25 \
	ADD R24<<2, R25, R25 \
	FMOVS F, (R25)

// func rows4Q2INEON(rows *byte, q *[4]*int8, s *[4]*float32, nsb, n int, out *[4]*float32, grid, signs *int8)
TEXT ·rows4Q2INEON(SB), NOSPLIT, $0-64
	MOVD rows+0(FP), R0
	MOVD n+32(FP), R10
	MOVD grid+48(FP), R11
	MOVD signs+56(FP), R12
	MOVD $0, R24
	VMOVI $2, V28.B16
	VMOVI $15, V27.B16
row4i:
	MOVD q+8(FP), R25
	MOVD 0(R25), R1
	MOVD 8(R25), R2
	MOVD 16(R25), R3
	MOVD 24(R25), R4
	MOVD s+16(FP), R25
	MOVD 0(R25), R5
	MOVD 8(R25), R6
	MOVD 16(R25), R7
	MOVD 24(R25), R8
	MOVD nsb+24(FP), R9
	VMOVI $0, V21.B16
	VMOVI $0, V22.B16
	VMOVI $0, V23.B16
	VMOVI $0, V24.B16
sb4i:
	MOVHU 72(R0), R17
	FMOVS R17, F17
	FCVTSH(17, 17)
	MOVD 64(R0), R17
	VMOV R17, V6.D[0]
	VAND V27.B16, V6.B16, V7.B16
	VUSHR $4, V6.B16, V6.B16
	ZIP1B(6, 7, 10)
	VMOVI $0, V8.B16
	VMOVI $1, V9.B16
	SCALESQ
	GBLOCK4(0, 0)
	GBLOCK4(8, 1)
	GBLOCK4(16, 2)
	GBLOCK4(24, 3)
	SCALESQ
	GBLOCK4(32, 0)
	GBLOCK4(40, 1)
	GBLOCK4(48, 2)
	GBLOCK4(56, 3)
	ADD $74, R0, R0
	SUBS $1, R9, R9
	BNE sb4i
	FADDP4S(21, 21, 21)
	FADDP4S(21, 21, 21)
	FADDP4S(22, 22, 22)
	FADDP4S(22, 22, 22)
	FADDP4S(23, 23, 23)
	FADDP4S(23, 23, 23)
	FADDP4S(24, 24, 24)
	FADDP4S(24, 24, 24)
	STOREQ(0, F21)
	STOREQ(1, F22)
	STOREQ(2, F23)
	STOREQ(3, F24)
	ADD $1, R24, R24
	SUBS $1, R10, R10
	BNE row4i
	RET
