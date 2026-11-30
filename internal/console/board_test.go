package console

import (
	"bytes"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
)

// TestBoardNotLive writes a line at each change of phase, at each tenth done and at each end.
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
	want := "depth (DA3-BASE): downloading\ndepth (DA3-BASE): downloading 50% 0.0s  5 / 10 MB\nlabel (siglip2): downloading\ndepth (DA3-BASE): compiling\n" +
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
	// back to the first of three rows and the footer each redraw
	if !strings.Contains(first, "\x1b[3A") {
		t.Errorf("a redraw does not go back to the first row: %q", first)
	}
	if !strings.Contains(written(), "\r\x1b[3A\x1b[Ja log line\n") {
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

// TestBoardFooter draws the footer under the rows.
func TestBoardFooter(t *testing.T) {
	var b liveBuffer
	bd := NewBoard(&b, []string{"depth (DA3-BASE)"})
	bd.SetFooter("0/1 ready  38 MB / 541 MB")
	time.Sleep(150 * time.Millisecond)
	bd.Close()
	liveLines.Lock()
	defer liveLines.Unlock()
	if !strings.Contains(b.String(), "waiting\x1b[0m\x1b[0m\x1b[K\n\x1b[1m0/1 ready  38 MB / 541 MB") {
		t.Errorf("no footer under the row: %q", b.String())
	}
}

// shortTerminal is a terminal of rows lines (rowsOf).
type shortTerminal struct {
	liveBuffer
	rows int
}

func (s *shortTerminal) Rows() int { return s.rows }

// TestBoardHeight cuts the parts' lines to the terminal's height: the rows and the footer all
// drawn, the parts of the first that fit and "+N more" for the rest, none of the next past it.
func TestBoardHeight(t *testing.T) {
	b := &shortTerminal{rows: 8}
	bd := NewBoard(b, []string{"image (FLUX.2-klein-4B)", "depth (DA3-BASE)"})
	var subs []SubRow
	for k := range 10 {
		subs = append(subs, SubRow{Mark: "·", Label: fmt.Sprintf("part%02d", k)})
	}
	bd.Set(0, PhaseCompile, -1, "3/10 programs")
	bd.SetSubs(0, subs)
	bd.Set(1, PhaseDownload, 0.5, "")
	bd.SetSubs(1, []SubRow{{Mark: "▸", Label: "model.safetensors"}})
	bd.SetFooter("0/2 ready")
	bd.Close()
	liveLines.Lock()
	s := b.String()
	liveLines.Unlock()
	last := s[strings.LastIndex(s, "\x1b[?7l\r"):]
	// 8 lines less one: the 2 rows, 4 of parts, the footer (Close then a newline)
	if n := strings.Count(strings.TrimSuffix(last, "\n"), "\n") + 1; n != 7 {
		t.Errorf("%d lines drawn on a terminal of 8: %q", n, last)
	}
	for _, want := range []string{"image (FLUX.2-klein-4B)", "depth (DA3-BASE)", "part00", "part02", "+7 more", "0/2 ready"} {
		if !strings.Contains(last, want) {
			t.Errorf("no %q in %q", want, last)
		}
	}
	for _, not := range []string{"part03", "model.safetensors"} {
		if strings.Contains(last, not) {
			t.Errorf("%q drawn past the height: %q", not, last)
		}
	}
}

// TestRowRest keeps the bar and the sizes at the start of the detail in a narrow terminal, and
// cuts the file's name after them.
func TestRowRest(t *testing.T) {
	detail := "1.23 / 7.75 GB  45.0 MB/s  2m10s left  diffusion_pytorch_model-00001-of-00003.safetensors from black-forest-labs/FLUX.2-klein-4B"
	got := rowRest("⠋", 0.16, 65*time.Second, detail, 80)
	if columnsIn(got) > 80 {
		t.Errorf("%d columns: %q", columnsIn(got), got)
	}
	for _, s := range []string{"▕", "16%", "1m05s", "1.23 / 7.75 GB", "2m10s left"} {
		if !strings.Contains(got, s) {
			t.Errorf("no %q in %q", s, got)
		}
	}
	// too narrow for a bar: the share and the sizes
	got = rowRest("⠋", 0.16, 65*time.Second, detail, 40)
	if strings.Contains(got, "▕") || !strings.Contains(got, "16%") || !strings.Contains(got, "1.23 / 7") {
		t.Errorf("narrow: %q", got)
	}
}

// TestTrackedBytes: a download's bytes (SetBytes) are told to a TrackedBytes, the last before Done.
func TestTrackedBytes(t *testing.T) {
	tr := &fakeTracker{}
	bar := NewTransferBar(tr, "downloading model.safetensors")
	bar.SetBytes(270, 541)
	bar.SetBytes(541, 541)
	bar.Done("541 MB in 4s")
	tr.mu.Lock()
	defer tr.mu.Unlock()
	if tr.done != 541 || tr.total != 541 {
		t.Errorf("bytes %d / %d", tr.done, tr.total)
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
	done, total                    int64
}

func (f *fakeTracker) Bytes(done, total int64) {
	f.mu.Lock()
	f.done, f.total = done, total
	f.mu.Unlock()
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

// TestBoardSubs draws a row's parts under it, and erases them when they go.
func TestBoardSubs(t *testing.T) {
	var b liveBuffer
	bd := NewBoard(&b, []string{"image (FLUX.2-klein-4B)", "depth (DA3-BASE)"})
	bd.Set(0, PhaseCompile, -1, "17/40 programs")
	bd.SetSubs(0, []SubRow{
		{Mark: "▸", Label: "dit_single_0.aimodel", Active: true, Frac: 0.4, Since: time.Now(), Detail: "(estimated)"},
		{Mark: "✓", Label: "17 compiled", Detail: "last ctx.aimodel 0.4s"},
		{Mark: "·", Label: "22 to compile", Detail: "dit_single_1.aimodel, dit_single_2.aimodel, …"},
	})
	time.Sleep(150 * time.Millisecond)
	liveLines.Lock()
	first := b.String()
	liveLines.Unlock()
	for _, want := range []string{"\n    ▸ dit_single_0.aimodel", "40%", "✓ 17 compiled", "· 22 to compile"} {
		if !strings.Contains(first, want) {
			t.Errorf("no %q in %q", want, first)
		}
	}
	bd.SetSubs(0, nil)
	time.Sleep(150 * time.Millisecond)
	bd.Close()
	liveLines.Lock()
	defer liveLines.Unlock()
	// 2 rows, 3 parts and the footer, then 2 rows and the footer: up 5, then up 2
	if !strings.Contains(b.String(), "\x1b[5A") || !strings.HasSuffix(strings.TrimSuffix(b.String(), "\n"), "\x1b[J\x1b[?7h") {
		t.Errorf("the lines of the parts are not erased: %q", b.String()[max(len(b.String())-300, 0):])
	}
}
