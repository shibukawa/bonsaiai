//go:build !arm64

package lowbit

import "github.com/shibukawa/bonsaiai/internal/mxfp4"

func (f Format) rowsKernel(out []float32, rows []byte, v *mxfp4.Vec) bool { return false }
