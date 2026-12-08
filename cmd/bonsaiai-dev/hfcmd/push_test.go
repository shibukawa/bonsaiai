package hfcmd

import (
	"context"
	"crypto/sha1"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/devopt"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// fakeHub is Hugging Face as bonsaiai-dev models hf push uses it: the API (whoami, a model's
// information, making a repository) and each repository's files (resolve) at its last commit,
// which the fake hf command (upload, as huggingface_hub 2 has it) copies a folder or a file into.
type fakeHub struct {
	dir  string // REPO/... : the files of each repository
	mu   sync.Mutex
	made map[string]bool
}

func (f *fakeHub) commit(repo string) string {
	h := sha1.New()
	root := filepath.Join(f.dir, repo)
	var names []string
	filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			names = append(names, p)
		}
		return nil
	})
	sort.Strings(names)
	for _, n := range names {
		b, _ := os.ReadFile(n)
		io.WriteString(h, n)
		h.Write(b)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func (f *fakeHub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	p := r.URL.Path
	switch {
	case p == "/api/whoami-v2":
		if r.Header.Get("Authorization") != "Bearer tok" {
			http.Error(w, "no", http.StatusUnauthorized)
			return
		}
		io.WriteString(w, `{"name":"me","orgs":[],"auth":{"accessToken":{"role":"write"}}}`)
	case p == "/api/repos/create":
		var body struct{ Name string }
		json.NewDecoder(r.Body).Decode(&body)
		f.made["me/"+body.Name] = true
		os.MkdirAll(filepath.Join(f.dir, "me", body.Name), 0o755)
	case strings.HasPrefix(p, "/api/models/"):
		repo, rev, _ := strings.Cut(strings.TrimPrefix(p, "/api/models/"), "/revision/")
		if repo == "openai/whisper-large-v3-turbo" {
			io.WriteString(w, `{"gated":false}`)
			return
		}
		if !f.made[repo] {
			http.NotFound(w, r)
			return
		}
		_ = rev
		json.NewEncoder(w).Encode(map[string]any{"sha": f.commit(repo), "gated": false})
	case strings.Contains(p, "/resolve/"):
		repo, rest, _ := strings.Cut(strings.TrimPrefix(p, "/"), "/resolve/")
		rev, file, _ := strings.Cut(rest, "/")
		if !f.made[repo] || rev != "main" && rev != f.commit(repo) {
			http.NotFound(w, r)
			return
		}
		http.ServeFile(w, r, filepath.Join(f.dir, repo, filepath.FromSlash(file)))
	default:
		http.NotFound(w, r)
	}
}

// bonsaiai-dev models hf push puts what the source holds in a repository of its namespace, as the
// commands look for it now (an export made before the version was written goes at the
// version), pins the commit in the definition file, and hf check finds it whole; a machine
// with only the hub then reads the export from there.
func TestPush(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the fake hf command is a shell script")
	}
	ctx := context.Background()
	work := t.TempDir()
	hub := &fakeHub{dir: filepath.Join(work, "hub"), made: map[string]bool{}}
	srv := httptest.NewServer(hub)
	defer srv.Close()
	defer func(e string) { shared.HubEndpoint = e }(shared.HubEndpoint)
	shared.HubEndpoint = srv.URL
	cli := filepath.Join(work, "hf")
	os.WriteFile(cli, []byte("#!/bin/sh\n[ \"$HF_TOKEN\" = tok ] && [ \"$1\" = upload ] || exit 2\n"+
		"mkdir -p \""+hub.dir+"/$2\"\nif [ -d \"$3\" ]; then cp -R \"$3\"/. \""+hub.dir+"/$2/$4/\"; else cp \"$3\" \""+hub.dir+"/$2/$4\"; fi\n"), 0o755)
	t.Setenv("BONSAIAI_HF_CLI", cli)
	t.Setenv("HF_TOKEN", "tok")
	t.Setenv("HF_HOME", filepath.Join(work, "hfhome"))
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(work, "config"))
	t.Setenv("LOCALAPPDATA", os.Getenv("XDG_CONFIG_HOME")) // the folder of settings on Windows
	t.Setenv("BONSAIAI_CACHE", filepath.Join(work, "cache"))
	t.Setenv(shared.SourceEnv, "file://"+filepath.ToSlash(filepath.Join(work, "share"))+"?writeback=true")
	t.Setenv(chat.ModelsEnv, "")
	defer func(c func(string) bool) { confirm = c }(confirm)
	confirm = func(string) bool { return true }
	defer chat.LoadModels(nil, false, nil)

	// the export, put in the source before its model had a version
	defs := filepath.Join(work, "models.yaml")
	os.WriteFile(defs, []byte("version: 1\nhub: {push: me}\nmodels:\n  whisper-large-v3-turbo:\n    machine: 8\n"+noPin), 0o644)
	if err := chat.LoadModels([]string{defs}, true, nil); err != nil {
		t.Fatal(err)
	}
	m, _ := chat.Lookup("whisper-large-v3-turbo")
	wants, err := amdWants(ctx, m)
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(work, "export")
	os.MkdirAll(dir, 0o755)
	os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(`{"kind":"whisper"}`), 0o644)
	if _, err := shared.Describe(dir, wants[0]); err != nil {
		t.Fatal(err)
	}
	if err := shared.PutEntry(ctx, shared.Sources()[0], dir); err != nil {
		t.Fatal(err)
	}
	// the model's own repository's files in the source: a small one goes beside the export, the
	// weights do not
	const whisperRepo, whisperCommit = "openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
	for name, body := range map[string]string{"config.json": `{"model_type":"whisper"}`, "model.safetensors": "weights"} {
		p := filepath.Join(work, name)
		os.WriteFile(p, []byte(body), 0o644)
		if err := shared.PutOriginal(ctx, shared.Sources()[0], whisperRepo, whisperCommit, name, p, ""); err != nil {
			t.Fatal(err)
		}
	}

	// the version written (the recipe's, models.whisper-large-v3-turbo.amd.version): it goes as vN
	rf, err := recipe.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	rm, _ := rf.AMDOf("whisper-large-v3-turbo")
	v := fmt.Sprintf("v%d", rm.Version)
	os.WriteFile(defs, []byte(fmt.Sprintf("version: 1\nhub: {push: me}\nmodels:\n  whisper-large-v3-turbo:\n    targets: {amd-xdna2: {version: %d}}\n    machine: 8\n", rm.Version)+noPin), 0o644)
	c := &devopt.Defs{Models: defs}
	if err := (PushCmd{Sel: []string{"whisper-large-v3-turbo/amd-xdna2"}, Write: defs}).Run(c); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(filepath.Join(hub.dir, "me/whisper-large-v3-turbo/amd-xdna2/whisper-large-v3-turbo.amd-npu2/"+v+"/entry.json"))
	var e shared.Entry
	if err := json.Unmarshal(b, &e); err != nil || e.Version != rm.Version || e.Pack != nil || len(e.Files) != 1 {
		t.Fatalf("on the hub (its files, not a pack): %s %v", b, err)
	}
	// the export's files as they are, not the source's pack
	expDir := filepath.Join(hub.dir, "me/whisper-large-v3-turbo", "amd-xdna2/whisper-large-v3-turbo.amd-npu2/"+v)
	if b, err := os.ReadFile(filepath.Join(expDir, "manifest.json")); err != nil || string(b) != `{"kind":"whisper"}` {
		t.Errorf("manifest.json on the hub: %q %v", b, err)
	}
	if _, err := os.Stat(filepath.Join(expDir, shared.PackFile)); err == nil {
		t.Error("the pack went to the hub")
	}
	for _, f := range []string{"config.json", "README.md"} {
		if _, err := os.Stat(filepath.Join(hub.dir, "me/whisper-large-v3-turbo", f)); err != nil {
			t.Error(err)
		}
	}
	orig := filepath.Join(hub.dir, "me/whisper-large-v3-turbo/original", whisperRepo)
	if b, err := os.ReadFile(filepath.Join(orig, "config.json")); err != nil || string(b) != `{"model_type":"whisper"}` {
		t.Errorf("original config.json on the hub: %q %v", b, err)
	}
	if _, err := os.Stat(filepath.Join(orig, "model.safetensors")); err == nil {
		t.Error("the weights went to the hub")
	}
	var lk shared.Lock
	if b, err := os.ReadFile(filepath.Join(orig, shared.LockName)); err != nil || json.Unmarshal(b, &lk) != nil || lk.Commit != whisperCommit || len(lk.Files) != 1 {
		t.Errorf("the lock of the original files on the hub: %+v %v", lk, err)
	}
	card, _ := os.ReadFile(filepath.Join(hub.dir, "me/whisper-large-v3-turbo/README.md"))
	if !strings.Contains(string(card), "base_model: openai/whisper-large-v3-turbo") || !strings.Contains(string(card), "base_model_relation: quantized") {
		t.Errorf("card:\n%s", card)
	}
	pinned, _ := os.ReadFile(defs)
	commit := hub.commit("me/whisper-large-v3-turbo")
	if !strings.Contains(string(pinned), "me/whisper-large-v3-turbo:\n        amd-xdna2: "+commit) {
		t.Fatalf("not pinned:\n%s", pinned)
	}

	// hf check: whole at the pinned commit (this repository only: the built-in models.yaml pins
	// bonsaiai's too, which the fake hub has not)
	if err := chat.LoadModels([]string{defs}, true, nil); err != nil {
		t.Fatal(err)
	}
	m, _ = chat.Lookup("whisper-large-v3-turbo")
	var report strings.Builder
	if n, err := checkPin(ctx, &report, m, "me/whisper-large-v3-turbo", "amd-xdna2", commit); n > 0 || err != nil {
		t.Errorf("check: %d problems, %v\n%s", n, err, report.String())
	}
	// pushed again: nothing to put
	if err := (PushCmd{Sel: []string{"whisper-large-v3-turbo/amd-xdna2"}, Write: defs}).Run(c); err == nil {
		t.Error("put again")
	}

	// another machine, no source: the export comes from the hub. The commit pinned for Macs too,
	// so that the small files of the model's own repository come from the hub on either
	pinned, _ = os.ReadFile(defs)
	os.WriteFile(defs, []byte(strings.Replace(string(pinned), "amd-xdna2: "+commit, "amd-xdna2: "+commit+"\n        apple: "+commit, 1)), 0o644)
	t.Setenv(shared.SourceEnv, "")
	t.Setenv("BONSAIAI_CACHE", filepath.Join(work, "cache2"))
	if err := chat.LoadModels([]string{defs}, true, nil); err != nil {
		t.Fatal(err)
	}
	m, _ = chat.Lookup("whisper-large-v3-turbo")
	wants, _ = amdWants(ctx, m)
	out := filepath.Join(work, "fetched")
	if _, err := shared.FetchEntry(ctx, shared.Sources(), wants[0].Path, func(x shared.Entry) bool { return chat.Takes(wants[0], x) }, out, nil); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(filepath.Join(out, "manifest.json")); string(b) != `{"kind":"whisper"}` {
		t.Errorf("fetched %q", b)
	}
	// and the small file of the model's own repository, from the hub too
	ss := shared.Sources()
	cfg := filepath.Join(work, "fetched-config.json")
	i, _, err := shared.FetchOriginal(ctx, ss, whisperRepo, whisperCommit, "config.json", "", cfg, nil)
	if err != nil || !shared.IsHub(ss[i]) {
		t.Fatalf("config.json: from layer %d, %v; want the hub", i, err)
	}
	if b, _ := os.ReadFile(cfg); string(b) != `{"model_type":"whisper"}` {
		t.Errorf("config.json from the hub: %q", b)
	}

	// hf card: as push made it, nothing goes; a line written by hand under the mark and a new
	// about in models.yaml, and the card goes again with both, the pins as they were
	readme := filepath.Join(hub.dir, "me/whisper-large-v3-turbo/README.md")
	before := hub.commit("me/whisper-large-v3-turbo")
	if err := (CardCmd{Model: []string{"whisper-large-v3-turbo"}}).Run(c); err != nil {
		t.Fatalf("card: %v", err)
	}
	if hub.commit("me/whisper-large-v3-turbo") != before {
		t.Error("the card went again unchanged")
	}
	card, _ = os.ReadFile(readme)
	os.WriteFile(readme, append(card, "\nChecked on a Ryzen AI 9 365.\n"...), 0o644)
	pinned, _ = os.ReadFile(defs)
	os.WriteFile(defs, []byte(strings.Replace(string(pinned), "  whisper-large-v3-turbo:\n", "  whisper-large-v3-turbo:\n    about: \"OpenAI's Whisper, turbo\"\n", 1)), 0o644)
	if err := (CardCmd{Model: []string{"whisper-large-v3-turbo"}}).Run(c); err != nil {
		t.Fatalf("card: %v", err)
	}
	card, _ = os.ReadFile(readme)
	if !strings.Contains(string(card), "OpenAI's Whisper, turbo.") || !strings.HasSuffix(string(card), keepMark+"\n\nChecked on a Ryzen AI 9 365.\n") {
		t.Errorf("the card made again:\n%s", card)
	}
	if after, _ := os.ReadFile(defs); !strings.Contains(string(after), "amd-xdna2: "+commit) {
		t.Errorf("a pin moved:\n%s", after)
	}
}

// noPin drops the built-in pin of whisper's export for AMD's NPU (models.yaml's exports): the
// tests of versions put an export of their own.
const noPin = "    exports:\n      amd-xdna2:\n        whisper-large-v3-turbo.amd-npu2: none\n"

// smallOriginal takes the configurations, templates and tokenizers of a model's own repository,
// not its weights, nor what is too large.
func TestSmallOriginal(t *testing.T) {
	for _, c := range []struct {
		name string
		size int64
		want bool
	}{
		{"config.json", 1 << 10, true},
		{"chat_template.jinja", 4 << 10, true},
		{"tokenizer.json", 32 << 20, true},
		{"vae/config.json", 1 << 10, true},
		{"model.safetensors", 1 << 10, false},
		{"split_files/diffusion_models/anima-turbo-v1.2.safetensors", 4 << 30, false},
		{"pytorch_model.bin", 1 << 10, false},
		{"model.gguf", 1 << 10, false},
		{"big.json", 64 << 20, false},
		{shared.LockName, 1 << 10, false},
		{".gitattributes", 1 << 10, false},
	} {
		if got := smallOriginal(c.name, c.size); got != c.want {
			t.Errorf("%s (%d bytes): %v, want %v", c.name, c.size, got, c.want)
		}
	}
}
