//go:build !(windows && amd64)

package qnnprep

import (
	"context"
	"io"
)

// Compile fails: QAIRT's x86-64 compiler is loaded by a windows/amd64 process (Run goes through
// the helper).
func Compile(context.Context, Request, io.Writer) error { return ErrUnsupported }
