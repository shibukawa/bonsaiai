//go:build arm64

package qnn

import (
	"os"
	"strings"
	"testing"
	"time"
)

// TestLoadProfile reads back the context binaries BONSAIAI_TEST_QNN_BIN (comma separated) with a
// profile and lists what the driver reports of it.
func TestLoadProfile(t *testing.T) {
	paths := os.Getenv("BONSAIAI_TEST_QNN_BIN")
	if paths == "" {
		t.Skip("BONSAIAI_TEST_QNN_BIN not set")
	}
	b := npu(t)
	for _, path := range strings.Split(paths, ",") {
		bin, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		p, err := b.NewProfile(ProfileDetailed)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		c, err := b.LoadContextProfiled(bin, p)
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(t0)
		evs, err := p.Events()
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%d MB in %v", len(bin)>>20, el.Round(time.Millisecond))
		var show func(evs []ProfileEvent, depth int)
		show = func(evs []ProfileEvent, depth int) {
			for _, e := range evs {
				t.Logf("%s%s: %d (unit %d, type %d)", strings.Repeat("  ", depth), e.Name, e.Value, e.Unit, e.Type)
				show(e.SubEvents, depth+1)
			}
		}
		show(evs, 1)
		t0 = time.Now()
		c.Close()
		t.Logf("  close %v", time.Since(t0).Round(time.Millisecond))
		p.Close()
	}
}
