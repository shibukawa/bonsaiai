package chat

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"

	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// TestFetchHubOriginals takes a small file of a model's own repository (config.json) from the
// repository of its conversions on Hugging Face (original/OWNER/NAME, hf push), checked against
// the lock there, without asking the model's own repository; a file that lock does not name, and
// one of a repository no model with conversions is converted from, are asked of the model's own.
func TestFetchHubOriginals(t *testing.T) {
	cacheHere(t)
	const config = `{"model_type": "x"}`
	lock, _ := json.Marshal(shared.Lock{Format: shared.LockFormat, Repo: "org/m", Commit: commitC,
		Files: map[string]shared.LockedFile{"config.json": {SHA256: sha256Hex(config), Size: int64(len(config))}}})
	var mu sync.Mutex
	var own []string // what the models' own repositories were asked
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/bonsaiai/orig-m/resolve/" + commitB + "/original/org/m/" + shared.LockName:
			w.Write(lock)
		case "/bonsaiai/orig-m/resolve/" + commitB + "/original/org/m/config.json":
			io.WriteString(w, config)
		case "/org/m/resolve/" + commitC + "/generation_config.json", "/org/other/resolve/main/config.json":
			mu.Lock()
			own = append(own, r.URL.Path)
			mu.Unlock()
			w.Header().Set("X-Repo-Commit", commitC)
			io.WriteString(w, "{}")
		default:
			if !strings.Contains(r.URL.Path, "/bonsaiai/") {
				mu.Lock()
				own = append(own, r.URL.Path)
				mu.Unlock()
			}
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	defer func(e string) { shared.HubEndpoint = e }(shared.HubEndpoint)
	shared.HubEndpoint = srv.URL
	defer func(u string) { hubURL = u }(hubURL)
	hubURL = srv.URL + "/"
	shared.SetHub(map[string][]shared.HubRepo{"m": {{Repo: "bonsaiai/orig-m", Pins: map[string]string{"amd-xdna2": commitB, "apple": commitB}}}},
		func() string { return "" }, nil)
	shared.SetHubOriginals(map[string][]string{"org/m": {"m"}})
	defer setHub(Catalog)

	ctx := context.Background()
	path, err := fetch(ctx, "org/m", "config.json", io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(path); string(b) != config {
		t.Errorf("config.json: %q", b)
	}
	if len(own) != 0 {
		t.Errorf("the model's own repository was asked: %q", own)
	}
	// not in the hub's lock, and of a repository no model on the hub is converted from
	for _, c := range [][2]string{{"org/m", "generation_config.json"}, {"org/other", "config.json"}} {
		if _, err := fetch(ctx, c[0], c[1], io.Discard); err != nil {
			t.Errorf("%s/%s: %v", c[0], c[1], err)
		}
	}
	if len(own) != 2 {
		t.Errorf("the models' own repositories were asked %q, want the two files the hub does not hold", own)
	}
}

// OriginalRepos are a model's own repository, then those of with, a repository once and without
// a revision.
func TestOriginalRepos(t *testing.T) {
	m := Model{Repo: "circlestone-labs/Anima", With: map[string]string{"diffusers": "circlestone-labs/Anima-Base-v1.0-Diffusers@abc", "same": "circlestone-labs/Anima"}}
	got := OriginalRepos(m)
	if want := []string{"circlestone-labs/Anima", "circlestone-labs/Anima-Base-v1.0-Diffusers"}; !slices.Equal(got, want) {
		t.Errorf("%q, want %q", got, want)
	}
}

func sha256Hex(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}
