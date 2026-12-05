package lowbit

import "github.com/shibukawa/bonsaiai/internal/mxfp4"

//go:noescape
func rowsQ2NEON(rows *byte, q *int8, s *float32, nsb, n int, out *float32, tab *byte)

//go:noescape
func rowsQ3NEON(rows *byte, q *int8, s *float32, nsb, n int, out *float32, tab *byte)

// The kernels' tables: the picks of block 0's k (sub block 0's for lanes 0-7, 1's for 8-15),
// then the levels (2c - top by code c).
var (
	q2tab = [32]byte{8: 1, 1, 1, 1, 1, 1, 1, 1, 16: 0xfd, 0xff, 1, 3}
	q3tab = [32]byte{8: 1, 1, 1, 1, 1, 1, 1, 1, 16: 0xf9, 0xfb, 0xfd, 0xff, 1, 3, 5, 7}
)

// rowsKernel is Rows by NEON: false where it has none.
func (f Format) rowsKernel(out []float32, rows []byte, v *mxfp4.Vec) bool {
	nsb := len(v.Q) / super
	if nsb == 0 || len(out) == 0 || f.Sub != 4 || len(rows) < len(out)*nsb*f.blockBytes() {
		return false
	}
	switch f.Bits {
	case 2:
		rowsQ2NEON(&rows[0], &v.Q[0], &v.S[0], nsb, len(out), &out[0], &q2tab[0])
	case 3:
		rowsQ3NEON(&rows[0], &v.Q[0], &v.S[0], nsb, len(out), &out[0], &q3tab[0])
	default:
		return false
	}
	return true
}
