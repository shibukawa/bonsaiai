package chat

// Fetching a model's files (Hugging Face, the commit it served), sharing what a conversion made
// and pruning the compile cache: what Prepare does around a conversion, apart from model.go,
// which is in the chat models' Core AI CodeHash (model-recipes.yaml apple.code): a change here
// changes no export.

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

var hubURL = "https://huggingface.co/"

// sharedMark is the file in a directory of programs that says ShareWeights went over it: the
// conversions share the weights of what they write since, and the programs written before were
// shared then.
const sharedMark = ".weights-shared"

// shareOnce makes the programs in dir that have the same weights share them on the disk
// (llm.ShareWeights), once per directory: the programs of 8 and 64 tokens per call written before
// conversions did it themselves.
func shareOnce(dir string, log io.Writer) {
	mark := filepath.Join(dir, sharedMark)
	if _, err := os.Stat(mark); err == nil {
		return
	}
	llm.ShareWeights(dir)
	os.WriteFile(mark, nil, 0o644)
}

// cacheAge is how long an entry of the compile cache stays unused before Load removes it.
const cacheAge = 30 * 24 * time.Hour

// pruneCache removes the entries of the compile cache that are not used any more (cache.Prune):
// those of programs deleted or not loaded for cacheAge.
func pruneCache(dir string, logf func(string, ...any)) {
	if dir == "" {
		return
	}
	if n, bytes, err := cache.Prune(dir, cacheAge); err == nil && n > 0 {
		logf("compile cache: removed %d entries not used any more (%.2f GiB)", n, float64(bytes)/(1<<30))
	}
}

// madePaged are the Core AI exports of models split at their attention converted here, put in
// the shared layers once their programs without weights are added (shareMade): putting one
// describes its files, which AddMass and AddSmaller change after the conversion.
var madePaged struct {
	sync.Mutex
	exports []string
}

// shareExport puts the Core AI export made here in the shared layers (llm.ShareExport), or,
// one split at its attention (paged), once Prepare has added its programs (shareMade).
func shareExport(ctx context.Context, export string, paged bool) {
	if !paged {
		llm.RefreshBuild(export) // its build record of all its programs, put or not
		llm.ShareExport(ctx, export)
		return
	}
	madePaged.Lock()
	madePaged.exports = append(madePaged.exports, export)
	madePaged.Unlock()
}

// shareMade puts the exports shareExport kept in the shared layers.
func shareMade(ctx context.Context) {
	madePaged.Lock()
	exports := madePaged.exports
	madePaged.exports = nil
	madePaged.Unlock()
	for _, e := range exports {
		llm.RefreshBuild(e) // its build record of all its programs (the attention's added), put or not
		llm.ShareExport(ctx, e)
	}
}

// errNotFound is the error of fetch for a file the repository does not have.
var errNotFound = errors.New("not in the repository")

// NotFound reports whether err is Fetch's for a file the repository does not have.
func NotFound(err error) bool { return errors.Is(err, errNotFound) }

// FetchConvertInputs downloads what converting repo's language model reads ahead of its build
// (airole.Role.FetchInputs): its checkpoint (FetchWeights), but for a model whose checkpoint is
// derived from the release a layer at a time while it is prepared (llm.HostDerived: Qwen3.6's,
// Inkling 2's), of which nothing is downloaded whole (Inkling-2-Mini's 19.5 GB were before).
func FetchConvertInputs(ctx context.Context, repo string, log io.Writer) error {
	if cfg, err := fetch(ctx, repo, "config.json", log); err == nil {
		if raw, err := os.ReadFile(cfg); err == nil {
			if a, err := llm.Detect(raw); err == nil && a.LoadConfig != nil {
				if m, err := a.LoadConfig(raw); err == nil {
					if _, derived := m.(llm.HostDerived); derived {
						return nil
					}
				}
			}
		}
	}
	_, err := FetchWeights(ctx, repo, log)
	return err
}

// FetchWeights puts the checkpoint of repo here (RepoDir): model.safetensors, or when the
// repository has it in several files (Qwen3.5-4B), its index model.safetensors.index.json and the
// files it names. It returns the path of model.safetensors, by which llm.OpenWeights opens either.
func FetchWeights(ctx context.Context, repo string, log io.Writer) (string, error) {
	single := filepath.Join(RepoDir(repo), "model.safetensors")
	index := single + ".index.json"
	if llm.NoCheckpoint(ctx) {
		// bonsaiai-dev models fetch --no-checkpoint: one here is taken as it is, else what needs it
		// is listed, not downloaded
		if weightsHere(single, index) {
			return single, nil
		}
		return single, &llm.NotFetchedError{What: single}
	}
	if _, err := os.Stat(index); err != nil {
		_, err := fetch(ctx, repo, "model.safetensors", log)
		if err == nil || !errors.Is(err, errNotFound) {
			return single, err
		}
		if _, err := fetch(ctx, repo, "model.safetensors.index.json", log); err != nil {
			return single, err
		}
	}
	files, err := shards(index)
	if err != nil {
		return single, err
	}
	var want []File
	for _, f := range files {
		want = append(want, File{repo, f})
	}
	return single, FetchFiles(ctx, want, log)
}

// weightsHere reports whether the checkpoint FetchWeights puts at single (or its index) is here
// whole: model.safetensors, else the index and every file it names.
func weightsHere(single, index string) bool {
	if _, err := os.Stat(single); err == nil {
		return true
	}
	files, err := shards(index)
	if err != nil {
		return false
	}
	for _, f := range files {
		if _, err := os.Stat(filepath.Join(filepath.Dir(single), f)); err != nil {
			return false
		}
	}
	return true
}

// shards are the files an index of a checkpoint in several files names, in order.
func shards(index string) ([]string, error) {
	raw, err := os.ReadFile(index)
	if err != nil {
		return nil, err
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, fmt.Errorf("chat: %s: %w", index, err)
	}
	var files []string
	for _, f := range idx.WeightMap {
		if f != filepath.Base(f) {
			return nil, fmt.Errorf("chat: %s names %q, not a file next to it", index, f)
		}
		if !slices.Contains(files, f) {
			files = append(files, f)
		}
	}
	slices.Sort(files)
	return files, nil
}

// fetchHF downloads a file of a Hugging Face repository to path (fetch). A download cut off goes
// on from where it stopped (path.part). A gated model's repository (401, 403) goes through gate:
// a token (hfToken), signing in, agreeing to the terms. repo is OWNER/NAME, or
// OWNER/NAME@REVISION for a revision other than main.
func fetchHF(ctx context.Context, repo, name, path string, log io.Writer) error {
	return fetchHFTee(ctx, repo, name, path, log, nil)
}

// fetchHFTee is fetchHF that also writes the file, when it comes whole from its start, to what
// tee returns for its size (nil: nowhere): the sources written back to (shared.StartTee).
func fetchHFTee(ctx context.Context, repo, name, path string, log io.Writer, tee func(size int64) io.Writer) error {
	repo, rev, _ := strings.Cut(repo, "@")
	url := hubURL + repo + "/resolve/" + cmp.Or(rev, "main") + "/" + name
	part := path + ".part"
	var have int64
	if fi, err := os.Stat(part); err == nil {
		have = fi.Size()
	}
	// the version of the file the part is of (its ETag): the rest is asked for only if the file
	// is still that one (If-Range), else the whole file comes again. A part of an earlier bonsaiai,
	// with no ETag kept, goes on as before
	etag, _ := os.ReadFile(part + ".etag")
	var resp *http.Response
	for try := 0; ; try++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return err
		}
		tok := hfToken()
		if tok != "" {
			req.Header.Set("Authorization", "Bearer "+tok)
		}
		if have > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
			if len(etag) > 0 {
				req.Header.Set("If-Range", string(etag))
			}
		}
		resp, err = http.DefaultClient.Do(req)
		if err != nil {
			return err
		}
		if (resp.StatusCode != http.StatusUnauthorized && resp.StatusCode != http.StatusForbidden) || try == 4 ||
			!isGated(ctx, repo) {
			break
		}
		resp.Body.Close()
		if log == nil {
			log = io.Discard
		}
		if err := gate(ctx, repo, resp.StatusCode, tok, log); err != nil {
			return err
		}
	}
	defer resp.Body.Close()
	flags := os.O_CREATE | os.O_WRONLY | os.O_TRUNC
	switch resp.StatusCode {
	case http.StatusOK:
		have = 0
	case http.StatusPartialContent:
		flags = os.O_CREATE | os.O_WRONLY | os.O_APPEND
	case http.StatusNotFound:
		return fmt.Errorf("chat: downloading %s: %s: %w", url, resp.Status, errNotFound)
	default:
		return fmt.Errorf("chat: downloading %s: %s", url, resp.Status)
	}
	total := int64(-1)
	if resp.ContentLength >= 0 {
		total = have + resp.ContentLength
	}
	noteCommit(repo, rev, resp)
	if e := resp.Header.Get("ETag"); e != "" && !strings.HasPrefix(e, "W/") {
		os.WriteFile(part+".etag", []byte(e), 0o644)
	} else {
		os.Remove(part + ".etag")
	}
	if err := cache.Room(resp.ContentLength, path, logLine(log)); err != nil {
		return err
	}
	f, err := os.OpenFile(part, flags, 0o644)
	if err != nil {
		return err
	}
	var dst io.Writer = f
	if tee != nil && resp.StatusCode == http.StatusOK && resp.ContentLength >= 0 {
		if w := tee(resp.ContentLength); w != nil {
			dst = io.MultiWriter(f, w) // w never fails nor holds the download back
		}
	}
	pw := &progress{w: dst, done: have, from: have, total: total, plan: planned(path),
		bar: console.NewTransferBar(log, fmt.Sprintf("downloading %s from %s", filepath.Base(name), repo))}
	_, err = io.Copy(pw, resp.Body)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		pw.bar.Done(fmt.Sprintf("stopped at %s: %v (run again to go on)", gb(pw.done, pw.total), err))
		return fmt.Errorf("chat: downloading %s: %w (run again to go on)", name, err)
	}
	pw.bar.Done(fmt.Sprintf("%s in %s to %s", gb(pw.done, -1), console.Duration(pw.bar.Elapsed()), filepath.Dir(path)))
	os.Remove(part + ".etag")
	return os.Rename(part, path)
}

// logLine writes a line on log (nil for nowhere).
func logLine(log io.Writer) func(string, ...any) {
	if log == nil {
		return nil
	}
	return func(format string, args ...any) { fmt.Fprintf(log, format+"\n", args...) }
}

// commits are the commits Hugging Face served the repositories' files of a revision from
// (X-Repo-Commit), by OWNER/NAME@REVISION: what a copy of a file is put under in a shared layer
// (docs/cache-sharing-design.md 7.1), never a branch's name.
var (
	commitsMu sync.Mutex
	commits   = map[string]string{}
)

var commitRE = regexp.MustCompile(`^[0-9a-f]{40}$`)

// noteCommit keeps the commit a response of the hub (or one it redirected from) names.
func noteCommit(repo, rev string, resp *http.Response) {
	for r := resp; r != nil; {
		if c := r.Header.Get("X-Repo-Commit"); commitRE.MatchString(c) {
			commitsMu.Lock()
			commits[repo+"@"+cmp.Or(rev, "main")] = c
			commitsMu.Unlock()
			return
		}
		if r.Request == nil {
			return
		}
		r = r.Request.Response
	}
}

// servedCommit is the commit noteCommit kept for repo (OWNER/NAME or OWNER/NAME@REVISION): the
// revision itself when it is a commit.
func servedCommit(repo string) (string, bool) {
	base, rev, _ := strings.Cut(repo, "@")
	if commitRE.MatchString(rev) {
		return rev, true
	}
	commitsMu.Lock()
	defer commitsMu.Unlock()
	c, ok := commits[base+"@"+cmp.Or(rev, "main")]
	return c, ok
}

// Fetch returns the path of a file of a model's repository (Model.Source) here (RepoDir), which
// it puts there unless it is there: from the machine's cache, the sources, the bundled models or
// Hugging Face (docs/cache-sharing-design.md 7).
func Fetch(ctx context.Context, repo, name string, log io.Writer) (string, error) {
	return fetch(ctx, repo, name, log)
}
