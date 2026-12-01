package ai

import (
	"context"
	"testing"
	"time"
)

// TestStartCompileLog: log stream starts, and ends when its context does (a Run's end); the
// switch turns it off. Nothing is compiled: it reads the log a moment.
func TestStartCompileLog(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	l := startCompileLog(ctx)
	if l == nil {
		cancel()
		t.Skip("no log stream here")
	}
	time.Sleep(300 * time.Millisecond)
	cancel()
	select {
	case <-l.exited:
	case <-time.After(5 * time.Second):
		t.Fatal("log stream still runs after its context ended")
	}
	t.Setenv("BONSAIAI_DEV", "prepare.compilelog=off")
	if l := startCompileLog(context.Background()); l != nil {
		t.Error("started with the switch off")
	}
}
