//go:build !arm64

package lowbit

import "github.com/shibukawa/bonsaiai/internal/mxfp4"

func (f Format) dotKernel(row []byte, v *mxfp4.Vec) (float32, bool) { return 0, false }
