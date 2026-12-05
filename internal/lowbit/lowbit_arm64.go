package lowbit

import "github.com/shibukawa/bonsaiai/internal/mxfp4"

//go:noescape
func dotQ2NEON(row *byte, q *int8, s *float32, nsb int) float32

//go:noescape
func dotQ3NEON(row *byte, q *int8, s *float32, nsb int, tab *byte) float32

// q3tab is dotQ3NEON's table.
var q3tab = [48]byte{
	0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2,
	1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3,
	1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
}

// dotKernel is Dot by NEON: false where it has none.
func (f Format) dotKernel(row []byte, v *mxfp4.Vec) (float32, bool) {
	nsb := len(v.Q) / super
	if nsb == 0 || f.Sub != 4 || len(row) < nsb*f.blockBytes() {
		return 0, false
	}
	switch f.Bits {
	case 2:
		return dotQ2NEON(&row[0], &v.Q[0], &v.S[0], nsb), true
	case 3:
		return dotQ3NEON(&row[0], &v.Q[0], &v.S[0], nsb, &q3tab[0]), true
	}
	return 0, false
}
