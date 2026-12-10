package lowbit

import (
	"encoding/binary"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// DecodeI8 decodes rows (RowBytes(cols) each) into dst (cols a row, int8, in a Vec's order:
// a value its sub block's k times its level) and ws (a block of 32's scale: its super block's
// d), for products of the rows with many vectors at once by SMMLA (mxfp4.RowsI8): a row is
// decoded once, not once for each 4 vectors (Rows4). False for a format without a decoder here
// (Q2I's grid).
func (f Format) DecodeI8(dst []int8, ws []float32, rows []byte, cols int) bool {
	nsb := cols / super
	n := len(rows) / f.RowBytes(cols)
	if f.Grid || f.Sub != 4 || nsb == 0 || n == 0 || len(dst) < n*cols || len(ws) < n*cols/mxfp4.Block {
		return false
	}
	return f.decodeKernel(dst, ws, rows, n*nsb)
}

// decodeGo is DecodeI8 without the kernel, for the tests: the values as dotGo reads them.
func (f Format) decodeGo(dst []int8, ws []float32, rows []byte, cols int) {
	rb, bb := f.RowBytes(cols), f.blockBytes()
	var lv [mxfp4.Block]int32
	for r := range len(rows) / rb {
		row := rows[r*rb : (r+1)*rb]
		for b := range cols / super {
			blk := row[b*bb : (b+1)*bb]
			d := vecops.F16Value(binary.LittleEndian.Uint16(blk[bb-2:]))
			for q := range super / mxfp4.Block {
				f.unpack(&lv, blk, q)
				blkv := b*super/mxfp4.Block + q
				ws[r*cols/mxfp4.Block+blkv] = d
				k0, k1 := int32(f.k(blk, 2*q)), int32(f.k(blk, 2*q+1))
				o := dst[r*cols+blkv*mxfp4.Block:]
				for j := range 8 {
					o[j], o[16+j] = int8(k0*lv[j]), int8(k0*lv[16+j])
					o[8+j], o[24+j] = int8(k1*lv[8+j]), int8(k1*lv[24+j])
				}
			}
		}
	}
}
