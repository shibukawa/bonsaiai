package console

import (
	"bytes"
	"strings"
	"sync"
	"testing"
	"time"
)

// TestBoardNotLive writes a line at each change of phase and at each end.
func TestBoardNotLive(t *testing.T) {
	var b bytes.Buffer
	bd := NewBoard(&b, []string{"depth (DA3-BASE)", "label (siglip2)"})
	bd.Set(0, PhaseDownload, 0.1, "1 / 10 MB")
	bd.Set(0, PhaseDownload, 0.5, "5 / 10 MB")
	bd.Set(1, PhaseDownload, -1, "")
	bd.Set(0, PhaseCompile, -1, "")
	bd.Done(0, "done in 3m", false)
	bd.Done(1, "failed: no room", true)
	bd.Close()
	want := "depth (DA3-BASE): downloading\nlabel (siglip2): downloading\ndepth (DA3-BASE): compiling\n" +
		"depth (DA3-BASE): done in 3m\nlabel (siglip2): failed: no room\n"
	if b.String() != want {
		t.Errorf("got %q, want %q", b.String(), want)
	}
}

// TestBoardLive draws every row in place, a log line goes above them, and the rows are drawn
// again below it.
func TestBoardLive(t *testing.T) {
	var b liveBuffer
	written := func() string {
		liveLines.Lock()
		defer liveLines.Unlock()
		return b.String()
	}
	bd := NewBoard(&b, []string{"depth (DA3-BASE)", "segment (EfficientSAM-S)", "label (siglip2)"})
	bd.Set(0, PhaseDownload, 0.25, "38 / 541 MB")
	bd.Set(1, PhaseCompile, -1, "[4/20] dit_blocks_0")
	time.Sleep(250 * time.Millisecond)
	first := written()
	Above(&b, "a log line\n")
	n := len(written())
	time.Sleep(250 * time.Millisecond)
	after := written()[n:]
	bd.Done(0, "done in 3m", false)
	bd.Close()
	for _, s := range []string{"downloading", "compiling", "waiting", "38 / 541 MB", "[4/20] dit_blocks_0"} {
		if !strings.Contains(first, s) {
			t.Errorf("the rows do not show %q: %q", s, first)
		}
	}
	// back to the first of three rows each redraw
	if !strings.Contains(first, "\x1b[2A") {
		t.Errorf("a redraw does not go back to the first row: %q", first)
	}
	if !strings.Contains(written(), "\r\x1b[2A\x1b[Ja log line\n") {
		t.Errorf("the log line does not erase the rows first: %q", written())
	}
	// after the log, drawn again from where the cursor is (not up into the log)
	if !strings.HasPrefix(after, "\x1b[?7l\r") || strings.HasPrefix(after, "\x1b[?7l\r\x1b[2A") {
		t.Errorf("the rows after the log: %q", after)
	}
	if !strings.Contains(written(), "✓ done in 3m") {
		t.Errorf("the ended row: %q", written())
	}
}

// TestTracked: a bar on a Tracker is told to it, not drawn.
func TestTracked(t *testing.T) {
	tr := &fakeTracker{}
	bar := NewTransferBar(tr, "downloading model.safetensors")
	bar.Set(0.5, "270 / 541 MB")
	time.Sleep(150 * time.Millisecond)
	bar.Done("541 MB in 4s")
	tr.mu.Lock()
	defer tr.mu.Unlock()
	if tr.label != "downloading model.safetensors" || tr.frac != 0.5 || tr.detail != "270 / 541 MB" || tr.result != "541 MB in 4s" {
		t.Errorf("tracked %+v", tr)
	}
	if tr.written != "" {
		t.Errorf("the bar wrote %q", tr.written)
	}
}

type fakeTracker struct {
	mu                             sync.Mutex
	label, detail, result, written string
	frac                           float64
}

func (f *fakeTracker) Write(p []byte) (int, error) {
	f.mu.Lock()
	f.written += string(p)
	f.mu.Unlock()
	return len(p), nil
}
func (f *fakeTracker) Track(label string) Tracked {
	f.mu.Lock()
	f.label = label
	f.mu.Unlock()
	return f
}
func (f *fakeTracker) Update(frac float64, detail string) {
	f.mu.Lock()
	f.frac, f.detail = frac, detail
	f.mu.Unlock()
}
func (f *fakeTracker) Done(result string) { f.mu.Lock(); f.result = result; f.mu.Unlock() }
