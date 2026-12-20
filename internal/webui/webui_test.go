package webui

import (
	"context"
	"errors"
	"io/fs"
	"sync/atomic"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/cachecmd"
)

func TestListModels(t *testing.T) {
	cat := &ai.Catalog{
		Models: []ai.ModelInfo{
			{Name: "LFM3-1.7B", Kind: "chat", Repo: "LiquidAI/LFM3-1.7B@abc", Downloaded: true},
			{Name: "whisper-large-v3-turbo", Kind: "transcribe", Repo: "openai/whisper-large-v3-turbo"},
		},
		Uses: []ai.UseInfo{{Name: "chat", Model: "LFM3-1.7B"}, {Name: "summarize", Model: "LFM3-1.7B"}},
	}
	st := cachecmd.State{
		Root: "/cache", Free: 10, Total: 100,
		Usage: cache.Usage{Bytes: 700, Units: []cache.Unit{
			{Name: "original/LiquidAI/LFM3-1.7B", Kind: "original", Model: "LiquidAI/LFM3-1.7B", Bytes: 500},
			{Name: "models/LFM3-1.7B", Kind: "models", Model: "lfm3-1.7b", Bytes: 150},
			{Name: "iron/x", Kind: "iron", Bytes: 50}, // of no model
		}},
		HeldModels: []string{"LFM3-1.7B"},
		UsageErr:   "a",
		DiskErr:    "a",
	}
	got := listModels(cat, st)
	if len(got.Models) != 2 {
		t.Fatalf("%+v", got.Models)
	}
	lfm, w := got.Models[0], got.Models[1]
	if lfm.DiskBytes != 650 || lfm.Units != 2 || !lfm.Loaded || len(lfm.Uses) != 2 {
		t.Fatalf("LFM3: %+v", lfm)
	}
	if w.DiskBytes != 0 || w.Loaded || len(w.Uses) != 0 {
		t.Fatalf("whisper: %+v", w)
	}
	if got.Cache.UsedBytes != 700 || got.Cache.ByKind["original"] != 500 || len(got.Cache.Errors) != 1 {
		t.Fatalf("cache %+v", got.Cache)
	}
}

func TestJobs(t *testing.T) {
	js := newJobs()
	var watched atomic.Int64
	watch := func() func() {
		watched.Add(1)
		return func() { watched.Add(-1) }
	}
	release := make(chan struct{})
	j := js.start(ModelsRequest{Action: "prepare", Models: []string{"m"}}, watch, func(ctx context.Context, req ModelsRequest, j *job) error {
		j.planned([]ai.Item{{Use: "chat", Model: "m", Download: 100}, {Use: "x", Model: "ready", Ready: true, Compiled: true}})
		j.progress(ai.Progress{Use: "chat", Model: "m", Stage: ai.StageDownload, Fraction: 0.5, Bytes: 50, TotalBytes: 100, Since: time.Now()})
		j.progress(ai.Progress{Use: "chat", Model: "m", Stage: ai.StageDownload, Message: "fetching a\nfetching b\n"})
		<-release
		return nil
	})
	if j.ID != 1 || j.State != "running" || watched.Load() != 1 {
		t.Fatalf("started %+v, watched %d", j, watched.Load())
	}
	v := js.version()
	waitFor(t, func() bool { l := js.list(); return len(l[0].Log) == 2 })
	if js.version() == v {
		t.Fatal("the version did not change")
	}
	l := js.list()[0]
	if len(l.Uses) != 2 || l.Uses[0].Stage != ai.StageDownload || l.Uses[0].Fraction != 0.5 || l.Uses[0].Bytes != 50 || l.Uses[1].Stage != ai.StageDone {
		t.Fatalf("uses %+v", l.Uses)
	}
	if l.Log[0] != "fetching a" || l.Log[1] != "fetching b" {
		t.Fatalf("log %q", l.Log)
	}
	close(release)
	waitFor(t, func() bool { return js.list()[0].State == "done" })
	waitFor(t, func() bool { return watched.Load() == 0 })
	if js.cancel(1) {
		t.Fatal("canceled an ended job")
	}

	// a job canceled, and one that fails
	c := js.start(ModelsRequest{Action: "download", Models: []string{"m"}}, watch, func(ctx context.Context, req ModelsRequest, j *job) error {
		<-ctx.Done()
		return ctx.Err()
	})
	f := js.start(ModelsRequest{Action: "download", Models: []string{"m"}}, watch, func(ctx context.Context, req ModelsRequest, j *job) error {
		return errors.New("no source has it")
	})
	if !js.cancel(c.ID) {
		t.Fatal("did not cancel")
	}
	waitFor(t, func() bool { return js.list()[1].State == "canceled" && js.list()[2].State == "failed" })
	if e := js.list()[f.ID-1].Error; e != "no source has it" {
		t.Fatalf("error %q", e)
	}

	// the oldest ended jobs go
	for range keptJobs + 5 {
		js.start(ModelsRequest{Models: []string{"m"}}, watch, func(context.Context, ModelsRequest, *job) error { return nil })
		waitFor(t, func() bool { l := js.list(); return l[len(l)-1].State == "done" })
	}
	if n := len(js.list()); n > keptJobs+1 {
		t.Fatalf("%d jobs kept", n)
	}
}

func TestAssets(t *testing.T) {
	for _, f := range []string{"assets/index.html", "assets/app.js", "assets/style.css"} {
		if _, err := fs.Stat(assets, f); err != nil {
			t.Error(err)
		}
	}
}

func waitFor(t *testing.T, ok func() bool) {
	t.Helper()
	for i := 0; !ok(); i++ {
		if i > 500 {
			t.Fatal("timed out")
		}
		time.Sleep(5 * time.Millisecond)
	}
}
