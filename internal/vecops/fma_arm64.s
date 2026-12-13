#include "textflag.h"

// func decaySubNEON(s, delta *float32, n int, decay, ka float32)
// n is a positive multiple of 16: s *= decay, then delta -= ka * s (fused).
TEXT ·decaySubNEON(SB), NOSPLIT, $0-32
	MOVD  s+0(FP), R0
	MOVD  delta+8(FP), R1
	MOVD  n+16(FP), R2
	MOVD  $decay+24(FP), R5
	VLD1R (R5), [V16.S4]
	MOVD  $ka+28(FP), R5
	VLD1R (R5), [V17.S4]

dsloop:
	VLD1   (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1   (R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFMUL  V16.S4, V0.S4, V0.S4
	VFMUL  V16.S4, V1.S4, V1.S4
	VFMUL  V16.S4, V2.S4, V2.S4
	VFMUL  V16.S4, V3.S4, V3.S4
	VFMLS  V17.S4, V0.S4, V4.S4
	VFMLS  V17.S4, V1.S4, V5.S4
	VFMLS  V17.S4, V2.S4, V6.S4
	VFMLS  V17.S4, V3.S4, V7.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R1)
	SUBS   $16, R2, R2
	BNE    dsloop
	RET

// func addScaledNEON(s, delta *float32, n int, ka float32)
// n is a positive multiple of 16: s += ka * delta (fused).
TEXT ·addScaledNEON(SB), NOSPLIT, $0-28
	MOVD  s+0(FP), R0
	MOVD  delta+8(FP), R1
	MOVD  n+16(FP), R2
	MOVD  $ka+24(FP), R5
	VLD1R (R5), [V17.S4]

asloop:
	VLD1   (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFMLA  V17.S4, V4.S4, V0.S4
	VFMLA  V17.S4, V5.S4, V1.S4
	VFMLA  V17.S4, V6.S4, V2.S4
	VFMLA  V17.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUBS   $16, R2, R2
	BNE    asloop
	RET
