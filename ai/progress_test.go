package ai

import (
	"context"
	"errors"
	"github.com/shibukawa/hwnpu/internal/airole"
	shared "github.com/shibukawa/hwnpu/internal/store"
	"io"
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

// TestItemReportLoadBar: a compile's load bar (console.NewLoadBar on the role's log) is the row's
// detail while it goes on.
func TestItemReportLoadBar(t *testing.T) {
	r := &itemReport{base: Progress{Use: "image", Item: 1, Items: 1}, emit: func(Progress) {}}
	r.set(StageCompile)
	b := console.NewLoadBar(r.writer(), "  loading dit_single_0.aimodel", 1<<20)
	time.Sleep(150 * time.Millisecond)
	r.mu.Lock()
	pr := r.progress()
	r.mu.Unlock()
	b.Done("1.0s")
	if !strings.Contains(pr.Detail, "loading dit_single_0.aimodel") {
		t.Errorf("detail %q", pr.Detail)
	}
}

// TestItemReportLoadsCounted: the loads done are counted, and between them the last one shows.
func TestItemReportLoadsCounted(t *testing.T) {
	r := &itemReport{base: Progress{Use: "image", Item: 1, Items: 1}, emit: func(Progress) {}}
	r.set(StageCompile)
	w := r.writer()
	for _, n := range []string{"text_0.aimodel", "dit_double_0.aimodel"} {
		console.NewLoadBar(w, "  loading "+n, 1<<20).Done("1.0s, all on the NPU")
	}
	r.mu.Lock()
	pr := r.progress()
	r.mu.Unlock()
	if pr.Detail != "2 loaded  last dit_double_0.aimodel 1.0s, all on the NPU" {
		t.Errorf("between: %q", pr.Detail)
	}
	b := console.NewLoadBar(w, "  loading dit_single_0.aimodel", 1<<20)
	time.Sleep(150 * time.Millisecond)
	r.mu.Lock()
	pr = r.progress()
	r.mu.Unlock()
	b.Done("1.0s")
	if !strings.HasPrefix(pr.Detail, "2 loaded  ") || !strings.HasSuffix(pr.Detail, "loading dit_single_0.aimodel") {
		t.Errorf("loading: %q", pr.Detail)
	}
}

// TestItemReportLastLine: a compile with no bar yet shows the last line of its log.
func TestItemReportLastLine(t *testing.T) {
	var last Progress
	r := &itemReport{base: Progress{Use: "image", Item: 1, Items: 1}, emit: func(pr Progress) { last = pr }}
	r.set(StageCompile)
	io.WriteString(r.writer(), "  compiling the programs of 1024 x 1024: a picture of one step\n")
	if last.Detail != "compiling the programs of 1024 x 1024: a picture of one step" {
		t.Errorf("detail %q", last.Detail)
	}
}

// fakeNotFetched is internal/llm's NotFetchedError as the ai package matches it.
type fakeNotFetched struct{}

func (fakeNotFetched) Error() string      { return "x.coreai is neither here nor in the sources" }
func (fakeNotFetched) NotFetched() string { return "x.coreai" }

// TestFetchInputs: a download ahead whose conversion is in no source fetches what it reads, on a
// machine that converts alone.
func TestFetchInputs(t *testing.T) {
	only := shared.WithFetchOnly(context.Background())
	for _, c := range []struct {
		name  string
		ctx   context.Context
		err   error
		fetch bool
	}{
		{"ahead", shared.WithInputsAhead(only), fakeNotFetched{}, true},
		{"fetch only", only, fakeNotFetched{}, false},
		{"no checkpoint", shared.WithInputsAhead(shared.WithNoCheckpoint(only)), fakeNotFetched{}, false},
		{"other error", shared.WithInputsAhead(only), errors.New("no room"), false},
		{"prepared", shared.WithInputsAhead(only), nil, false},
	} {
		fetched := false
		role := &airole.Role{FetchInputs: func(airole.PrepareEnv) error { fetched = true; return nil }}
		fetchInputs(role, airole.PrepareEnv{Ctx: c.ctx}, c.err)
		if fetched != c.fetch {
			t.Errorf("%s: fetched %v", c.name, fetched)
		}
	}
	fetchInputs(&airole.Role{}, airole.PrepareEnv{Ctx: shared.WithInputsAhead(only)}, fakeNotFetched{}) // no FetchInputs
}
