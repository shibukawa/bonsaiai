#include "textflag.h"

#define FADDP4S(m, n, d) WORD $(0x6E20D400 | (m)<<16 | (n)<<5 | (d)) // pairwise
#define FMAX4S(m, n, d) WORD $(0x4E20F400 | (m)<<16 | (n)<<5 | (d))  // d = max(n, m)

// func scores4x128(dst, keys, q *float32, n int, scale float32)
// dst[g] = scale · Σ_h max(0, q_h · keys[g]) for n keys of 128 and 4 heads' queries of 128 (q,
// head after head): the indexer's scores of its groups.
TEXT ·scores4x128(SB), NOSPLIT, $0-36
	MOVD dst+0(FP), R0
	MOVD keys+8(FP), R1
	MOVD q+16(FP), R2
	MOVD n+24(FP), R3
	FMOVS scale+32(FP), F31
	VMOVI $0, V30.B16
	CBZ R3, done
group:
	VMOVI $0, V16.B16
	VMOVI $0, V17.B16
	VMOVI $0, V18.B16
	VMOVI $0, V19.B16
	MOVD R2, R4
	ADD $512, R2, R6
	ADD $1024, R2, R7
	ADD $1536, R2, R8
	MOVD $8, R5
chunk:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R4), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R6), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1.P 64(R7), [V12.S4, V13.S4, V14.S4, V15.S4]
	VLD1.P 64(R8), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V0.S4, V4.S4, V16.S4
	VFMLA V0.S4, V8.S4, V17.S4
	VFMLA V0.S4, V12.S4, V18.S4
	VFMLA V0.S4, V20.S4, V19.S4
	VFMLA V1.S4, V5.S4, V16.S4
	VFMLA V1.S4, V9.S4, V17.S4
	VFMLA V1.S4, V13.S4, V18.S4
	VFMLA V1.S4, V21.S4, V19.S4
	VFMLA V2.S4, V6.S4, V16.S4
	VFMLA V2.S4, V10.S4, V17.S4
	VFMLA V2.S4, V14.S4, V18.S4
	VFMLA V2.S4, V22.S4, V19.S4
	VFMLA V3.S4, V7.S4, V16.S4
	VFMLA V3.S4, V11.S4, V17.S4
	VFMLA V3.S4, V15.S4, V18.S4
	VFMLA V3.S4, V23.S4, V19.S4
	SUBS $1, R5, R5
	BNE chunk
	FADDP4S(17, 16, 24)
	FADDP4S(19, 18, 25)
	FADDP4S(25, 24, 26)
	FMAX4S(30, 26, 26)
	FADDP4S(26, 26, 27)
	FADDP4S(27, 27, 27)
	FMULS F31, F27, F27
	FMOVS.P F27, 4(R0)
	SUBS $1, R3, R3
	BNE group
done:
	RET
