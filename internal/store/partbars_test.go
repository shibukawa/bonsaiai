package store

import (
	"context"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
)

// trackLog is a log that takes its bars as rows (console.Tracker), as ai.Plan.Run's does.
type trackLog struct {
	mu   sync.Mutex
	bars []*trackBar
}

func (l *trackLog) Write(b []byte) (int, error) { return len(b), nil }

func (l *trackLog) Track(label string) console.Tracked {
	l.mu.Lock()
	defer l.mu.Unlock()
	b := &trackBar{label: label}
	l.bars = append(l.bars, b)
	return b
}

type trackBar struct {
	mu          sync.Mutex
	label       string
	done, total int64
	hasBytes    bool
	result      string
	ended       bool
}

func (b *trackBar) Update(float64, string) {}

func (b *trackBar) Bytes(done, total int64) {
	b.mu.Lock()
	b.done, b.total, b.hasBytes = done, total, true
	b.mu.Unlock()
}

func (b *trackBar) Done(result string) {
	b.mu.Lock()
	b.result, b.ended = result, true
	b.mu.Unlock()
}

// TestPartBars downloads an export of two programs and files at the top to a log that takes its
// bars as rows: a bar for each program, named as its part, telling no bytes; the entry's bar
// tells all its bytes, once.
func TestPartBars(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	ctx := context.Background()
	exp := filepath.Join(t.TempDir(), "m.coreai")
	write(t, filepath.Join(exp, "a.aimodel", "main.mlirb"), strings.Repeat("a", 3000))
	write(t, filepath.Join(exp, "a.aimodel", "bonsaiai-io-s512.json"), "{}")
	write(t, filepath.Join(exp, "b.aimodel", "main.mlirb"), strings.Repeat("b", 5000))
	write(t, filepath.Join(exp, "b.aimodel", "weights", "w.bin"), strings.Repeat("w", 100))
	write(t, filepath.Join(exp, "tokenizer.json"), strings.Repeat("t", 200))
	recipe := map[string]string{"model": "m", "commit": "abc"}
	rel := EntryPath("m", "any", "m.coreai", VersionDir(0, false, Fingerprint(recipe)))
	e := describeAt(t, exp, rel, recipe)
	root := t.TempDir()
	s := Source{Store: Dir{Name: "nas", Root: root}, Writeback: true}
	if err := PutEntry(ctx, s, exp); err != nil {
		t.Fatal(err)
	}
	log := &trackLog{}
	out := filepath.Join(t.TempDir(), "m.coreai")
	if _, err := FetchEntry(ctx, []Source{{Store: Dir{Name: "nas", Root: root}}}, rel, func(Entry) bool { return true }, out, log); err != nil {
		t.Fatal(err)
	}
	if err := Verify(out, true); err != nil {
		t.Error(err)
	}
	var labels []string
	var bytes int64
	for _, b := range log.bars {
		name, _, _ := strings.Cut(b.label, " from ") // then the source
		labels = append(labels, name)
		if !b.ended || strings.Contains(b.result, "failed") {
			t.Errorf("%s: ended %v, %q", b.label, b.ended, b.result)
		}
		if b.hasBytes {
			bytes += b.done
		}
	}
	slices.Sort(labels[1:]) // the programs, as they started
	want := []string{"downloading m.coreai", "downloading a.aimodel", "downloading b.aimodel"}
	if !slices.Equal(labels, want) {
		t.Errorf("bars %q, want %q", labels, want)
	}
	if bytes != e.Bytes() {
		t.Errorf("bytes told %d, want %d (the entry's, once)", bytes, e.Bytes())
	}

	// on a log that is no Tracker the entry has its bar alone (none here: nil)
	if _, err := FetchEntry(ctx, []Source{{Store: Dir{Name: "nas", Root: root}}}, rel, func(Entry) bool { return true }, out+"2", nil); err != nil {
		t.Fatal(err)
	}
}

// TestPartOrder: a part's files together, the largest part first, the files at the top as a part.
func TestPartOrder(t *testing.T) {
	e := Entry{Files: []File{
		{Path: "a.aimodel/main.mlirb", Size: 30},
		{Path: "a.aimodel/bonsaiai-io-s.json", Size: 1},
		{Path: "b.aimodel/main.mlirb", Size: 50},
		{Path: "top.json", Size: 40},
		{Path: "b.aimodel/bonsaiai-io-s.json", Size: 2},
	}}
	var got []string
	for _, i := range partOrder(e) {
		got = append(got, e.Files[i].Path)
	}
	want := []string{"b.aimodel/main.mlirb", "b.aimodel/bonsaiai-io-s.json", "top.json", "a.aimodel/main.mlirb", "a.aimodel/bonsaiai-io-s.json"}
	if !slices.Equal(got, want) {
		t.Errorf("order %q, want %q", got, want)
	}
}
