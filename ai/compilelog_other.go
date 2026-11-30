//go:build !darwin

package ai

import "context"

// startCompileLog is nil off a Mac: no Neural Engine compiler's log to read.
func startCompileLog(ctx context.Context) *compileLog { return nil }
