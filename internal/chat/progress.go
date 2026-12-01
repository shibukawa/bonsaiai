package chat

// The progress of a download, kept apart from model.go: model.go is the code of the chat models'
// conversions whose hash (internal/recipe CodeHash, apple.code) asks for a new version of their
// exports when it changes; how a download shows itself changes none of them (a progress bar
// changed in model.go asked 23 models for a new version, 2026-12-01).

import (
	"fmt"
	"io"
	"time"

	"github.com/shibukawa/bonsaiai/internal/console"
)

// progress writes through and shows how far a download is on its bar: the bytes, the speed and
// the time left. For a file of the files Expect looked up, the bytes and the time left are also
// those of all of them still to come.
type progress struct {
	w                 io.Writer
	done, from, total int64 // total < 0: not known
	plan              *plannedFile
	bar               *console.Bar
	last              time.Time
}

func (p *progress) Write(b []byte) (int, error) {
	n, err := p.w.Write(b)
	p.done += int64(n)
	if p.plan != nil {
		planWrote(p.plan, p.done)
	}
	p.bar.SetBytes(p.done, p.total)
	if time.Since(p.last) >= 200*time.Millisecond {
		p.last = time.Now()
		frac := -1.0
		detail := gb(p.done, p.total)
		left := p.total - p.done
		if p.plan != nil {
			if done, total := planNow(); total > p.total {
				detail += ", all " + gb(done, total)
				left = total - done
			}
		}
		if sec := p.bar.Elapsed().Seconds(); sec > 0.5 {
			rate := float64(p.done-p.from) / sec
			detail += fmt.Sprintf("  %.1f MB/s", rate/1e6)
			if p.total > 0 && rate > 0 {
				detail += ", " + console.Duration(time.Duration(float64(left)/rate*float64(time.Second))) + " left"
			}
		}
		if p.total > 0 {
			frac = float64(p.done) / float64(p.total)
		}
		p.bar.Set(frac, detail)
	}
	return n, err
}

// gb is bytes (of total, when known) for a person: "1.23 / 4.18 GB", "12.30 MB", "2.11 kB".
func gb(n, total int64) string {
	unit, div := "GB", 1e9
	switch m := max(n, total); {
	case m < 1e6:
		unit, div = "kB", 1e3
	case m < 1e9:
		unit, div = "MB", 1e6
	}
	if total < 0 {
		return fmt.Sprintf("%.2f %s", float64(n)/div, unit)
	}
	return fmt.Sprintf("%.2f / %.2f %s", float64(n)/div, float64(total)/div, unit)
}
