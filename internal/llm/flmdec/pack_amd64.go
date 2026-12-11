package flmdec

import "golang.org/x/sys/cpu"

var havePackAVX512 = cpu.X86.HasAVX512F && cpu.X86.HasAVX512BW && cpu.X86.HasAVX512DQ && cpu.X86.HasAVX512VL

//go:noescape
func packRowAVX512(dst *byte, src *uint16, n int)

//go:noescape
func foldTokAVX512(s *float32, k, kn *uint16, u, w *float32, alpha float32)
