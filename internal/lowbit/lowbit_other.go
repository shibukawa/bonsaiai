//go:build !arm64

package lowbit

import "github.com/shibukawa/bonsaiai/internal/mxfp4"

func (f Format) rowsKernel(out []float32, rows []byte, v *mxfp4.Vec) bool { return false }

func (f Format) rows4Kernel(out *[4][]float32, rows []byte, v *[4]*mxfp4.Vec) bool { return false }

func (f Format) decodeKernel(dst []int8, ws []float32, rows []byte, nsb int) bool { return false }
