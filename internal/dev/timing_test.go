package dev

import (
	"strings"
	"testing"
	"time"
)

func TestTimingLog(t *testing.T) {
	var b strings.Builder
	l := &timingLog{w: &b}
	t0 := time.Unix(1000, 0)
	ms := time.Millisecond
	l.run("dit_blocks:0", t0, t0.Add(450*ms), 0, 0)
	l.aside("dit_blocks bank read", 20*ms, 300e6)
	l.aside("dit_blocks bank read", 20*ms, 300e6)
	l.run("model/part0.mlpackage", t0.Add(460*ms), t0.Add(470*ms), 2048, 1024)
	if b.Len() != 0 {
		t.Fatalf("written before 5 s: %q", b.String())
	}
	l.run("dit_blocks:0", t0.Add(4800*ms), t0.Add(5250*ms), 0, 0) // 4.33 s after: not between runs
	out := b.String()
	for _, want := range []string{
		"timing: 3 runs, running 910ms, between runs 10ms, wall 5.25s\n",
		"dit_blocks bank read", "2 x   20.000 ms  (aside)    300.0 MB   15.0 GB/s",
		"dit_blocks:0", "2 x  450.000 ms\n",
		"model/part0.mlpackage", "in      2.0 KB out      1.0 KB",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("no %q in\n%s", want, out)
		}
	}
	if l.stats != nil || l.calls != 0 {
		t.Error("not started again after the write")
	}
	b.Reset()
	l.run("vae_s9:0", t0.Add(6*time.Second), t0.Add(6100*ms), 0, 0)
	l.flush() // as the idle timer does
	if !strings.Contains(b.String(), "timing: 1 runs, running 100ms") || !strings.Contains(b.String(), "vae_s9:0") {
		t.Errorf("the last runs not written:\n%s", b.String())
	}
	b.Reset()
	l.flush()
	if b.Len() != 0 {
		t.Errorf("an empty flush wrote %q", b.String())
	}
}
