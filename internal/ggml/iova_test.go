package ggml

import (
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

// TestHTPSessionsIOVA: with GGML_HEXAGON_DEVICES=N, buffers of 1 GiB (weights) on each session
// HTP_IOVA_GB lists ("12,6"), to see whether a session's mapping limit (about 16 GiB) is its own or
// the process's.
func TestHTPSessionsIOVA(t *testing.T) {
	spec := os.Getenv("HTP_IOVA_GB")
	if spec == "" || os.Getenv(EnvDir) == "" {
		t.Skip("HTP_IOVA_GB or " + EnvDir + " not set")
	}
	l, err := Load("")
	if err != nil {
		t.Fatal(err)
	}
	cd, err := l.DeviceByName("CPU")
	if err != nil {
		t.Fatal(err)
	}
	cpu, err := l.Open(cd)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close(cpu)
	total := 0
	for i, s := range strings.Split(spec, ",") {
		want, _ := strconv.Atoi(s)
		name := "HTP" + strconv.Itoa(i)
		if want == 0 {
			continue
		}
		d, err := l.DeviceByName(name)
		if err != nil {
			t.Fatal(err)
		}
		be, err := l.Open(d)
		if err != nil {
			t.Fatal(err)
		}
		defer l.Close(be)
		got := 0
		var ws []Tensor
		for range want {
			c, err := l.NewCtx(1, 1)
			if err != nil {
				t.Fatal(err)
			}
			w := c.New1D(F32, 1<<28)
			buf, err := c.Alloc(be)
			if err != nil {
				t.Logf("%s: allocating GiB %d failed (%d GiB in all so far): %v", name, got+1, total, err)
				break
			}
			l.MarkWeights(buf)
			defer l.FreeBuffer(buf)
			ws = append(ws, w)
			got++
			total++
		}
		// a graph reading a little of every buffer, so that the session maps them all
		c, err := l.NewCtx(4*len(ws)+4, 4096)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Free()
		y := c.View1D(ws[0], 64, 0)
		for _, w := range ws[1:] {
			y = c.Add(y, c.View1D(w, 64, 0))
		}
		y = c.Output(c.Scale(y, 1))
		g := c.Graph(4096, y)
		sc, err := l.NewScheduler([]Backend{be, cpu}, 4096)
		if err != nil {
			t.Fatal(err)
		}
		defer sc.Free()
		if err := sc.Alloc(g); err != nil {
			t.Fatal(err)
		}
		if err := sc.Compute(g); err != nil {
			t.Fatalf("%s: computing over %d GiB: %v", name, got, err)
		}
		t.Logf("%s: %d of %d GiB mapped and read (%d splits)", name, got, want, sc.Splits())
		if hold, _ := strconv.Atoi(os.Getenv("HTP_IOVA_HOLD")); hold > 0 {
			time.Sleep(time.Duration(hold) * time.Second) // its mappings kept, for another process to try
		}
	}
}
