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
	if f.Grid {
		return f.rowsGridKernel(out, rows, v)
	}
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

//go:noescape
func rows4Q2NEON(rows *byte, q *[4]*int8, s *[4]*float32, nsb, n int, out *[4]*float32, tab *byte)

//go:noescape
func rows4Q3NEON(rows *byte, q *[4]*int8, s *[4]*float32, nsb, n int, out *[4]*float32, tab *byte)

// rows4Kernel is Rows of four vectors (out[i] theirs, each of the rows' length) by NEON: false
// where it has none.
func (f Format) rows4Kernel(out *[4][]float32, rows []byte, v *[4]*mxfp4.Vec) bool {
	nsb := len(v[0].Q) / super
	n := len(out[0])
	if f.Grid {
		return f.rows4GridKernel(out, rows, v)
	}
	if nsb == 0 || n == 0 || f.Sub != 4 || len(rows) < n*nsb*f.blockBytes() {
		return false
	}
	var q [4]*int8
	var s, o [4]*float32
	for i := range 4 {
		if len(v[i].Q) != len(v[0].Q) || len(out[i]) != n {
			return false
		}
		q[i], s[i], o[i] = &v[i].Q[0], &v[i].S[0], &out[i][0]
	}
	switch f.Bits {
	case 2:
		rows4Q2NEON(&rows[0], &q, &s, nsb, n, &o, &q2tab[0])
	case 3:
		rows4Q3NEON(&rows[0], &q, &s, nsb, n, &o, &q3tab[0])
	default:
		return false
	}
	return true
}

//go:noescape
func rowsQ2INEON(rows *byte, q *int8, s *float32, nsb, n int, out *float32, grid, signs *int8)

// rowsGridKernel is rowsKernel of Q2I.
func (f Format) rowsGridKernel(out []float32, rows []byte, v *mxfp4.Vec) bool {
	nsb := len(v.Q) / super
	if nsb == 0 || len(out) == 0 || len(rows) < len(out)*nsb*f.blockBytes() {
		return false
	}
	grid()
	rowsQ2INEON(&rows[0], &v.Q[0], &v.S[0], nsb, len(out), &out[0], &gridMag[0][0], &signMask[0][0])
	return true
}

//go:noescape
func rows4Q2INEON(rows *byte, q *[4]*int8, s *[4]*float32, nsb, n int, out *[4]*float32, grid, signs *int8)

// rows4GridKernel is rows4Kernel of Q2I.
func (f Format) rows4GridKernel(out *[4][]float32, rows []byte, v *[4]*mxfp4.Vec) bool {
	nsb := len(v[0].Q) / super
	n := len(out[0])
	if nsb == 0 || n == 0 || len(rows) < n*nsb*f.blockBytes() {
		return false
	}
	var q [4]*int8
	var s, o [4]*float32
	for i := range 4 {
		if len(v[i].Q) != len(v[0].Q) || len(out[i]) != n {
			return false
		}
		q[i], s[i], o[i] = &v[i].Q[0], &v[i].S[0], &out[i][0]
	}
	grid()
	rows4Q2INEON(&rows[0], &q, &s, nsb, n, &o, &gridMag[0][0], &signMask[0][0])
	return true
}

//go:noescape
func decodeQ2NEON(rows *byte, nsb int, dst *int8, ws *float32, tab *byte)

//go:noescape
func decodeQ3NEON(rows *byte, nsb int, dst *int8, ws *float32, tab *byte)

// decodeKernel is DecodeI8 of nsb super blocks by NEON.
func (f Format) decodeKernel(dst []int8, ws []float32, rows []byte, nsb int) bool {
	switch f.Bits {
	case 2:
		decodeQ2NEON(&rows[0], nsb, &dst[0], &ws[0], &q2tab[0])
	case 3:
		decodeQ3NEON(&rows[0], nsb, &dst[0], &ws[0], &q3tab[0])
	default:
		return false
	}
	return true
}
