//go:build !amd64

package iron

func scoresBF16(q, k []uint16, out []float32, stride int) { scoresBF16Go(q, k, out, stride) }

func rowMax(w []float32) float32 { return rowMaxGo(w) }

func rowShift(w []float32, m float32) { rowShiftGo(w, m) }

func rowSumScale(w, vs []float32) float32 { return rowSumScaleGo(w, vs) }

func valuesI8(acc, w []float32, v []int8, n, stride int) { valuesI8Go(acc, w, v, n, stride) }
