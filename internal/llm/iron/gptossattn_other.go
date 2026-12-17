//go:build !amd64

package iron

func scoresI8(q []float32, k []int8, out []float32) { scoresI8Go(q, k, out) }

func valuesI8(acc, w []float32, v []int8, n, stride int) { valuesI8Go(acc, w, v, n, stride) }
