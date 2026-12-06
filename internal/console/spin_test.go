package console

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestSpinOverLog draws a spinner on a writer of Log, whose own writes take the live lines' lock
// that a spinner draws holding: it went on drawing nothing, its first draw waiting on itself
// (bonsaiai-audio generate -m sfx on a terminal, with bonsaiaid's call waiting for it).
func TestSpinOverLog(t *testing.T) {
	f, err := os.Create(filepath.Join(t.TempDir(), "terminal"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	lw := logWriter{f} // what Log gives for a terminal of colors
	done := make(chan struct{})
	go func() {
		defer close(done)
		stop := Spin(lw, "reading the description")
		time.Sleep(150 * time.Millisecond) // a redraw of the ticker too
		stop()
		lw.Write([]byte(" 9 tokens in 0.4s\n"))
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Spin over a writer of Log hangs")
	}
	b, err := os.ReadFile(f.Name())
	if err != nil {
		t.Fatal(err)
	}
	if s := string(b); !strings.Contains(s, "reading the description ⠋ 0s") || !strings.Contains(s, "9 tokens in 0.4s") {
		t.Errorf("wrote %q", s)
	}
}

// TestDirectKeepsTheSize reads the terminal's size through logWriter's Direct, which bars and
// boards draw with: it said 0 (not known), and their lines were not cut to the width.
func TestDirectKeepsTheSize(t *testing.T) {
	f, err := os.Create(filepath.Join(t.TempDir(), "terminal"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	lw := logWriter{f}
	if got, want := columnsOf(lw.Direct()), columnsOf(lw); got != want {
		t.Errorf("columnsOf(Direct) = %d, columnsOf(logWriter) = %d", got, want)
	}
	if got, want := rowsOf(lw.Direct()), rowsOf(lw); got != want {
		t.Errorf("rowsOf(Direct) = %d, rowsOf(logWriter) = %d", got, want)
	}
}
