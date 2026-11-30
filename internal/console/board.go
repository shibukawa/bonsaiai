package console

import (
	"fmt"
	"io"
	"strings"
	"sync"
	"time"
)

// Phase is what a row of a Board is doing: the word shown and its color.
type Phase struct{ Word, Color string }

// The phases of making a model ready (ai.Plan.Run).
var (
	PhaseWaiting  = Phase{"waiting", gray}
	PhaseDownload = Phase{"downloading", "\x1b[34m"}
	PhaseConvert  = Phase{"converting", "\x1b[33m"}
	PhaseCompile  = Phase{"compiling", "\x1b[35m"}
	PhaseToBuild  = Phase{"to build", gray} // downloaded, its build waiting for the one before
)

// Board is rows of progress, one for each of several things going on together (the models a
// prepare makes ready: one downloads while another compiles), and a line of them all under them
// (SetFooter): on a terminal each row is the label, its phase in its color, a spinner, a bar, the
// share done, the time in the phase and a detail, all redrawn ten times a second until Close; a
// log written meanwhile through Log goes above them (Above). Elsewhere it writes a line when a row
// changes phase, at each tenth of it done, and when it ends.
type Board struct {
	w     io.Writer
	live  bool
	start time.Time
	line  *liveLine
	width int // the labels' column, the longest's (at most boardLabel)

	mu     sync.Mutex
	rows   []boardRow
	footer string
	shown  int // the lines on the screen now, the cursor at the end of the last

	done, exited chan struct{}
}

type boardRow struct {
	label  string
	phase  Phase
	since  time.Time // when the phase began
	start  time.Time // when the row left waiting
	frac   float64   // < 0: not known
	detail string
	result string // when ended
	ended  bool
	failed bool
	tenth  int // the tenths of the phase written, on no terminal
}

// boardLabel is the most columns of the labels' column.
const boardLabel = 32

// NewBoard starts rows for labels, each waiting.
func NewBoard(w io.Writer, labels []string) *Board {
	now := time.Now()
	b := &Board{w: w, live: w != nil && Live(w), start: now}
	for _, l := range labels {
		b.rows = append(b.rows, boardRow{label: l, phase: PhaseWaiting, since: now, frac: -1})
		b.width = max(b.width, min(columnsIn(l), boardLabel))
	}
	if !b.live {
		return b
	}
	if d, ok := w.(interface{ Direct() io.Writer }); ok {
		b.w = d.Direct() // drawn holding the live lines' lock (Log's own writes take it)
	}
	b.line = pushLine()
	b.line.height = len(b.rows) + 1 // and the footer
	b.done, b.exited = make(chan struct{}), make(chan struct{})
	b.draw(0)
	go func() {
		defer close(b.exited)
		t := time.NewTicker(100 * time.Millisecond)
		defer t.Stop()
		for i := 1; ; i++ {
			select {
			case <-b.done:
				return
			case <-t.C:
				b.draw(i)
			}
		}
	}()
	return b
}

// Set says that row i is in phase p, how far (0 to 1; negative when not known) and what to show
// after its bar.
func (b *Board) Set(i int, p Phase, frac float64, detail string) {
	b.mu.Lock()
	r := &b.rows[i]
	changed := r.phase != p
	if changed {
		r.phase, r.since, r.tenth = p, time.Now(), 0
		if r.start.IsZero() && p != PhaseWaiting {
			r.start = r.since
		}
	}
	r.frac, r.detail = min(frac, 1), detail
	line := ""
	switch t := int(r.frac * 10); {
	case b.live || b.w == nil:
	case changed:
		line = fmt.Sprintf("%s: %s", r.label, p.Word)
	case r.frac >= 0 && t > r.tenth && t < 10:
		// a download of an hour in a log file: a line at each tenth, with its sizes
		r.tenth = t
		line = fmt.Sprintf("%s: %s %d%% %s  %s", r.label, p.Word, t*10, Duration(time.Since(r.since)), detail)
	}
	b.mu.Unlock()
	if line != "" {
		fmt.Fprintln(b.w, strings.TrimRight(line, " "))
	}
}

// Footer is the line SetFooter said.
func (b *Board) Footer() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.footer
}

// SetFooter says the line drawn under the rows on a terminal (of them all: the bytes downloaded
// and to download, the time left), and after it the time since the board began.
func (b *Board) SetFooter(s string) {
	b.mu.Lock()
	b.footer = s
	b.mu.Unlock()
}

// Done ends row i with result (failed: in red).
func (b *Board) Done(i int, result string, failed bool) {
	b.mu.Lock()
	r := &b.rows[i]
	r.ended, r.failed, r.result = true, failed, result
	label := r.label
	b.mu.Unlock()
	if !b.live && b.w != nil {
		fmt.Fprintf(b.w, "%s: %s\n", label, result)
	}
}

// Close draws the rows a last time and leaves them.
func (b *Board) Close() {
	if !b.live {
		return
	}
	close(b.done)
	<-b.exited
	b.line.end(func() {
		b.drawLocked(0)
		io.WriteString(b.w, "\n")
	})
}

func (b *Board) draw(i int) {
	b.line.draw(func() { b.drawLocked(i) })
}

// drawLocked draws the rows over those drawn before (holding the live lines' lock).
func (b *Board) drawLocked(i int) {
	b.mu.Lock()
	rows := append([]boardRow(nil), b.rows...)
	footer := b.footer
	b.mu.Unlock()
	cols := columnsOf(b.w)
	var s strings.Builder
	s.WriteString("\x1b[?7l\r")
	if b.shown > 1 && !b.line.cleared {
		fmt.Fprintf(&s, "\x1b[%dA", b.shown-1)
	}
	for k, r := range rows {
		if k > 0 {
			s.WriteString("\n")
		}
		// the label and the bar's part are cut to the width each (barLine), with wrapping off
		s.WriteString(b.rowLine(r, spinFrames[i%len(spinFrames)], cols) + reset + "\x1b[K")
	}
	s.WriteString("\n")
	if footer != "" {
		footer += "  " + Duration(time.Since(b.start)) + " in all"
		if cols > 0 {
			footer = cut(footer, cols-1)
		}
		s.WriteString("\x1b[1m" + footer + reset)
	}
	s.WriteString("\x1b[K\x1b[?7h")
	io.WriteString(b.w, s.String())
	b.shown, b.line.cleared = len(rows)+1, false
}

// rowLine is a row: its label padded to the labels' column, then its phase or result.
func (b *Board) rowLine(r boardRow, spin string, cols int) string {
	label := shorten(r.label, b.width)
	label += strings.Repeat(" ", b.width-columnsIn(label))
	if r.ended {
		color, mark := green, "✓"
		if r.failed {
			color, mark = "\x1b[31m", "✗"
		}
		return label + "  " + color + mark + " " + r.result + reset
	}
	word := fmt.Sprintf("%-11s", r.phase.Word)
	switch r.phase {
	case PhaseWaiting:
		return label + "  " + gray + word + reset
	case PhaseToBuild:
		// nothing going on: no spinner
		return label + "  " + gray + word + reset + " " + r.detail
	}
	room := 0 // the columns after the phase's word, 0: not known
	if cols > 0 {
		room = max(cols-1-b.width-2-columnsIn(word), 1)
	}
	return label + "  " + r.phase.Color + word + reset + rowRest(spin, r.frac, time.Since(r.since), r.detail, room)
}

// rowRest is a row after its phase: the spinner, the bar, the share done, the time and the
// detail, cut to room columns (0: not known). The bar is kept (narrower down to rowBarMin) while
// the detail has rowDetailMin columns: the detail puts first what is to be seen (the sizes, the
// time left) and last what may be cut off (a file's name). A row that made the detail the bar's
// label and its sizes, as long as the terminal, showed neither the bar nor the sizes (2026-11-30).
func rowRest(spin string, frac float64, elapsed time.Duration, detail string, room int) string {
	const rowBarMin, rowDetailMin = 8, 30
	pct, tail := "", " "+Duration(elapsed)
	if frac >= 0 {
		pct = fmt.Sprintf(" %3.0f%%", frac*100)
	}
	width := 0
	if frac >= 0 {
		width = barWidth
		if room > 0 {
			// " ⠋" + " ▕" + bar + "▏" + pct + tail + "  " + detail
			fixed := 2 + 3 + columnsIn(pct) + columnsIn(tail) + 2
			width = min(barWidth, room-fixed-min(columnsIn(detail), rowDetailMin))
			if width < rowBarMin {
				width = 0
			}
		}
	}
	var s strings.Builder
	fmt.Fprintf(&s, " %s", spin)
	if width > 0 {
		full := int(frac * float64(width))
		fmt.Fprintf(&s, " ▕%s%s▏", strings.Repeat("█", full), strings.Repeat("░", width-full))
	}
	s.WriteString(pct + tail)
	if detail != "" {
		s.WriteString("  " + detail)
	}
	if room > 0 {
		return cut(s.String(), room)
	}
	return s.String()
}
