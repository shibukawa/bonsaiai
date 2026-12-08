package decode

//go:noescape
func decodeI8Asm(dst, src *byte, groups int)

//go:noescape
func decodeI4Asm(dst, src *byte, groups int)

// decodeI8 writes groups of KVInt8 from src as fp16 into dst (2·kvGroup bytes a group).
func decodeI8(dst, src []byte, groups int) {
	if groups <= 0 {
		return
	}
	_, _ = dst[2*kvGroup*groups-1], src[(2+kvGroup)*groups-1]
	decodeI8Asm(&dst[0], &src[0], groups)
}

// decodeI4 writes groups of KVInt4 from src as fp16 into dst.
func decodeI4(dst, src []byte, groups int) {
	if groups <= 0 {
		return
	}
	_, _ = dst[2*kvGroup*groups-1], src[(2+kvGroup/2)*groups-1]
	decodeI4Asm(&dst[0], &src[0], groups)
}
