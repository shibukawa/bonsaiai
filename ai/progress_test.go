package ai

import (
	"context"
	"errors"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/console"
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

// TestFooterActualDownload: a model whose download ahead ends takes what came in place of the
// estimate in the sum.
func TestFooterActualDownload(t *testing.T) {
	var b strings.Builder
	d := newDisplay(&b, true)
	d.stage(Progress{Use: "depth", Model: "DA3-BASE", Stage: StageQueued, Item: 1, Items: 2, TotalBytes: 500e6})
	d.stage(Progress{Use: "image", Model: "FLUX.2-klein-4B", Stage: StageQueued, Item: 2, Items: 2})
	d.stage(Progress{Use: "depth", Model: "DA3-BASE", Stage: StageDownload, Item: 1, Items: 2, TotalBytes: 500e6})
	d.stage(Progress{Use: "depth", Model: "DA3-BASE", Stage: StageDownloaded, Item: 1, Items: 2})
	footer := d.board.Footer()
	d.finish(nil)
	if strings.Contains(footer, "500 MB") {
		t.Errorf("the estimate is still in the sum: %q", footer)
	}
}

// TestDisplayParts: a compiling use's row shows its programs loaded of all, the one loading, and
// those to come; the footer counts the programs of all the uses.
func TestDisplayParts(t *testing.T) {
	var b strings.Builder
	d := newDisplay(&b, true)
	planned := []Part{{Name: "text_0.aimodel", Bytes: 3e8, Here: true, Compile: true}, {Name: "dit_double_0.aimodel", Bytes: 5e8, Here: true, Compile: true},
		{Name: "dit_single_0.aimodel", Bytes: 3e8, Here: true, Compile: true}, {Name: "other files", Bytes: 1e8, Here: true}}
	d.stage(Progress{Use: "image", Model: "FLUX.2-klein-4B", Stage: StageQueued, Item: 1, Items: 1, Planned: planned})
	r := &itemReport{base: Progress{Use: "image", Model: "FLUX.2-klein-4B", Item: 1, Items: 1}, emit: d.stage}
	r.set(StageCompile)
	w := r.writer()
	console.NewLoadBar(w, "  loading text_0.aimodel", 1<<20).Done("9.0s, all on the NPU")
	bar := console.NewLoadBar(w, "  loading dit_double_0.aimodel", 1<<20)
	time.Sleep(150 * time.Millisecond)
	footer := d.board.Footer()
	bar.Done("1.0s")
	d.finish(nil)
	if !strings.Contains(footer, "programs 1/3") {
		t.Errorf("footer %q", footer)
	}
	got := b.String() // no terminal: a line at each program loaded
	for _, want := range []string{"loaded text_0.aimodel 9.0s, all on the NPU (1/3 programs)", "loaded dit_double_0.aimodel 1.0s (2/3 programs)"} {
		if !strings.Contains(got, want) {
			t.Errorf("no %q in %q", want, got)
		}
	}
}

// TestDisplayPartsCompiled: a program compiled here before counts as done from the start, and
// the row waiting says how many of all are to compile.
func TestDisplayPartsCompiled(t *testing.T) {
	planned := []Part{{Name: "text_0.aimodel", Bytes: 3e8, Here: true, Compile: true, Compiled: true}, {Name: "dit_double_0.aimodel", Bytes: 5e8, Here: true, Compile: true},
		{Name: "dit_single_0.aimodel", Bytes: 3e8, Here: true, Compile: true, Prebuilt: true}, {Name: "other files", Bytes: 1e8, Here: true}}
	if got, want := partsSummary(planned), "2 of 3 programs"; got != want {
		t.Errorf("summary %q, want %q", got, want)
	}
	var b strings.Builder
	d := newDisplay(&b, true)
	d.stage(Progress{Use: "image", Model: "FLUX.2-klein-4B", Stage: StageQueued, Item: 1, Items: 1, Planned: planned})
	r := &itemReport{base: Progress{Use: "image", Model: "FLUX.2-klein-4B", Item: 1, Items: 1}, emit: d.stage, planned: planned}
	r.set(StageCompile)
	footer := d.board.Footer()
	w := r.writer()
	console.NewLoadBar(w, "  loading dit_double_0.aimodel", 1<<20).Done("1.0s")
	d.finish(nil)
	if !strings.Contains(footer, "programs 1/3") {
		t.Errorf("footer %q", footer)
	}
	if got := b.String(); !strings.Contains(got, "loaded dit_double_0.aimodel 1.0s (2/3 programs)") {
		t.Errorf("no load counted with the compiled one in %q", got)
	}
}

// TestPartName: the bars' labels name the parts as Item.Parts do.
func TestPartName(t *testing.T) {
	for label, want := range map[string]string{
		"  [ 3/13] dit_blocks_0.aimodel":                   "dit_blocks_0.aimodel",
		"  loading dit_single_0.aimodel":                   "dit_single_0.aimodel",
		"downloading model.safetensors from owner/name":    "model.safetensors",
		"  loading prog.aimodel#s512x512":                  "prog.aimodel",
		"  loading /abs/dir/x.coreai/dit_double_1.aimodel": "dit_double_1.aimodel",
		"  [ 2/4] c262144-q8 (Qwen3-0.6B)":                 "c262144-q8",
		// a program of an export downloading (store's part bars)
		"downloading dit_blocks_0.aimodel from nas (webdav https://h:5006/llm)": "dit_blocks_0.aimodel",
		"  loading 504x504/vit.aimodel":                                         "504x504/vit.aimodel",
		"  loading /abs/da3-v1.coreai/504x378/head.aimodel":                     "504x378/head.aimodel",
		"  loading /abs/rtmdet-r1-fp16-640.coreai/model.aimodel":                "rtmdet-r1-fp16-640.coreai",
	} {
		if got := partName(label); got != want {
			t.Errorf("%q: %q, want %q", label, got, want)
		}
	}
}

// TestLearnParts: a use whose role tells no parts learns them from the exports its preparing
// looked for, here; and the store's record names the exports of one prepared before.
func TestLearnParts(t *testing.T) {
	export := filepath.Join(cache.Root(), "learn-parts", "m-v1.coreai")
	if err := os.MkdirAll(filepath.Join(export, "a.aimodel"), 0o755); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(export, "a.aimodel", "main.mlirb"), make([]byte, 10), 0o644)
	os.WriteFile(filepath.Join(export, "tables.safetensors"), make([]byte, 3), 0o644)
	if _, err := shared.Describe(export, shared.Entry{Kind: "coreai"}); err != nil {
		t.Fatal(err)
	}
	if err := cache.WriteDone(export+".done", export); err != nil {
		t.Fatal(err)
	}
	var last Progress
	r := &itemReport{base: Progress{Use: "chat", Item: 1, Items: 1}, emit: func(pr Progress) { last = pr }}
	ctx := r.seeing(context.Background())
	shared.ExportSeen(ctx, export)
	shared.ExportSeen(ctx, export)
	r.learnParts(ctx)
	r.set(StageDownloaded)
	if len(last.Planned) != 2 || last.Planned[0].Name != "a.aimodel" || !last.Planned[0].Compile || !last.Planned[0].Here {
		t.Errorf("planned %+v", last.Planned)
	}
	var f airole.Files
	f.Set("packages", filepath.Join(export, "a.parts.json"), filepath.Join(export, "b.parts.json"))
	f.Set("config", "/elsewhere/config.json")
	if got := exportsOf(f); len(got) != 1 || got[0] != export {
		t.Errorf("exports %v", got)
	}
}
