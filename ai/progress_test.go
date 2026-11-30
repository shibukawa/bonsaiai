package ai

import (
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/shibukawa/hwnpu/internal/console"
)

// TestItemReportBytes: a model's row adds up the bytes of its downloads (one done, one going)
// against Item.Download, and its detail starts with them, the file's name last.
func TestItemReportBytes(t *testing.T) {
	var mu sync.Mutex
	var last Progress
	r := &itemReport{base: Progress{Use: "image", Item: 1, Items: 1}, expect: 4e9,
		emit: func(pr Progress) { mu.Lock(); last = pr; mu.Unlock() }}
	r.set(StageQueued)
	if last.TotalBytes != 4e9 || last.Bytes != 0 {
		t.Fatalf("queued: %+v", last)
	}
	r.set(StageDownload)
	w := r.writer()
	a := console.NewTransferBar(w, "downloading a.safetensors from owner/name")
	a.SetBytes(1e9, 1e9)
	a.Done("1 GB")
	b := console.NewTransferBar(w, "downloading b.safetensors from owner/name")
	b.SetBytes(5e8, 2e9)
	time.Sleep(250 * time.Millisecond) // told to the row ten times a second
	r.mu.Lock()
	pr := r.progress()
	r.mu.Unlock()
	b.Done("stopped")
	if pr.Bytes != 1.5e9 || pr.TotalBytes != 4e9 || pr.Fraction != 0.375 {
		t.Errorf("bytes %d / %d, %.3f", pr.Bytes, pr.TotalBytes, pr.Fraction)
	}
	if !strings.HasPrefix(pr.Detail, "1.50 / 4.00 GB") || !strings.HasSuffix(pr.Detail, "  b.safetensors") {
		t.Errorf("detail %q", pr.Detail)
	}
	// more than the definitions said: the total grows
	c := console.NewTransferBar(w, "downloading c.safetensors from owner/name")
	c.SetBytes(1e9, 3e9)
	time.Sleep(250 * time.Millisecond)
	r.mu.Lock()
	pr = r.progress()
	r.mu.Unlock()
	c.Done("stopped")
	if pr.TotalBytes != 1.5e9+3e9 {
		t.Errorf("total %d", pr.TotalBytes)
	}
}
