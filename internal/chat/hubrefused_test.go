package chat

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// No one at the terminal: the gated repository of a model's conversions refuses the machine (no
// token, its terms not agreed), and the pinned export stops with that refusal, which says what to
// do, once; not "in no source", not "looking further", and the repository is asked whether it is
// gated once in the process. A machine that converts (a builder) stops too: nothing is converted
// unasked (BONSAIAI_MODEL_HUB=false converts it).
func TestHubRefusedStopsReader(t *testing.T) {
	cacheHere(t)
	t.Setenv("HF_TOKEN", "")
	t.Setenv("HF_HOME", t.TempDir())
	hubRefused.Clear()
	t.Cleanup(hubRefused.Clear)
	var api, resolve atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/api/models/bonsaiai/gated-m":
			api.Add(1)
			fmt.Fprint(w, `{"id":"bonsaiai/gated-m","gated":"auto"}`)
		case strings.HasPrefix(r.URL.Path, "/bonsaiai/gated-m/resolve/"):
			resolve.Add(1)
			http.Error(w, "Access to model bonsaiai/gated-m is restricted.", http.StatusUnauthorized)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	defer func(e string) { shared.HubEndpoint = e }(shared.HubEndpoint)
	shared.HubEndpoint = srv.URL
	defer func(u string) { hubURL = u }(hubURL)
	hubURL = srv.URL + "/"
	defer func(f func() bool) { interactive = f }(interactive)
	interactive = func() bool { return false }

	name := "gated-m.amd-npu2"
	digest := "sha256:" + strings.Repeat("ab", 32)
	defs := "version: 1\nmodels:\n  gated-m:\n    kind: image\n    from: hf:someone/gated-m\n" +
		"    license: {id: mit, url: \"https://example.com\", class: open}\n" +
		"    hub: {bonsaiai/gated-m: {amd-xdna2: " + commitA + "}}\n" +
		"    exports:\n      amd-xdna2:\n        " + name + ": v1 " + digest + "\n"
	if _, err := withSources(t, nil, defs); err != nil {
		t.Fatal(err)
	}
	defer setHub(Catalog)
	m, ok := Lookup("gated-m")
	if !ok {
		t.Fatal("no gated-m")
	}
	reader := llm.WithFetchOnly(context.Background())
	for i := range 2 {
		var log strings.Builder
		d, err := AMDPinned(reader, m, name, isExport, &log)
		if d != "" || !errors.Is(err, shared.ErrHubRefused) || !strings.Contains(err.Error(), "agree at "+srv.URL+"/bonsaiai/gated-m") {
			t.Fatalf("call %d: %q %v", i, d, err)
		}
		if strings.Contains(log.String(), "looking further") || strings.Contains(log.String(), "in no source") {
			t.Errorf("call %d said more than the refusal:\n%s", i, log.String())
		}
	}
	if n := api.Load(); n != 1 {
		t.Errorf("asked %d times whether the repository is gated, want once", n)
	}

	var log strings.Builder
	if d, err := AMDPinned(context.Background(), m, name, isExport, &log); d != "" || !errors.Is(err, shared.ErrHubRefused) {
		t.Errorf("builder: %q %v", d, err)
	}
	if _, err := shared.ReadEntry(filepath.Join(AMDRoot(), name)); err == nil {
		t.Error("an entry was written")
	}
}
