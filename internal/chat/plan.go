package chat

import (
	"cmp"
	"context"
	"io"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/console"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// File is a file of a model's repository and where fetch puts it.
type File struct {
	Repo string // as fetch takes it: OWNER/NAME or OWNER/NAME@REVISION
	Name string // in the repository
}

// pinnedIn is the repository and the name in it of file f that models.yaml pins for model m
// (sha256): ROLE/FILE is a file of the repository the model reads as ROLE (with), any other one
// of the model's own.
func pinnedIn(m Model, f string) (repo, name string) {
	if role, rest, ok := strings.Cut(f, "/"); ok && m.With[role] != "" {
		return m.With[role], rest
	}
	return m.Source(), f
}

// PinnedFiles are the files models.yaml pins for model m (sha256), each in its repository
// (pinnedIn), in order: what a model whose files are all pinned (Anima) downloads, its release
// named by models.yaml alone.
func PinnedFiles(m Model) []File {
	var out []File
	for _, f := range slices.Sorted(maps.Keys(m.SHA256)) {
		repo, name := pinnedIn(m, f)
		out = append(out, File{Repo: repo, Name: name})
	}
	return out
}

// Path is where the file is kept (RepoDir).
func (f File) Path() string { return filepath.Join(RepoDir(f.Repo), filepath.FromSlash(f.Name)) }

// plan is the files Expect looked up that are not fetched yet (their sizes and the bytes
// written so far), and the bytes of those fetched since, for a download's bar to show the time
// left of all of them.
var plan struct {
	mu       sync.Mutex
	files    map[string]*plannedFile // by the cleaned path
	finished int64
}

type plannedFile struct{ size, written int64 }

// Expect looks up the sizes of the files that are not here yet (all at once), so that the bars
// of their downloads, one after another, show the bytes and the time left of all of them. A file
// of no size known (an s3 source, a repository that asks to sign in) is left out of the sum.
func Expect(ctx context.Context, files []File) {
	t0 := time.Now()
	var mu sync.Mutex
	sizes := map[string]int64{}
	var missing []File
	for _, f := range files {
		if _, err := os.Stat(f.Path()); err != nil {
			missing = append(missing, f)
		}
	}
	_ = syncx.ForEachAll(context.Background(), 8, missing, func(_ context.Context, f File) error {
		if n, ok := fileSize(ctx, f.Repo, f.Name); ok {
			mu.Lock()
			sizes[filepath.Clean(f.Path())] = n
			mu.Unlock()
		}
		return nil
	})
	if len(sizes) > 0 {
		console.Looked(len(sizes), time.Since(t0))
	}
	plan.mu.Lock()
	defer plan.mu.Unlock()
	if plan.files == nil {
		plan.files = map[string]*plannedFile{}
	}
	for p, n := range sizes {
		f := &plannedFile{size: n}
		if fi, err := os.Stat(p + ".part"); err == nil && fi.Size() <= n {
			f.written = fi.Size() // a download cut off goes on from there
		}
		plan.files[p] = f
	}
}

// FetchFiles is Fetch of each of files, store.FetchStreams at a time, after Expect (so that the
// bar of each, the one the console draws being the one started last, shows the bytes and the
// time left of all of them): from a NAS over Wi-Fi four files come in about twice as fast as one
// (2026-11-17). The first error stops the files not started yet and is returned.
func FetchFiles(ctx context.Context, files []File, log io.Writer) error {
	Expect(ctx, files)
	err := syncx.ForEach(ctx, max(1, shared.FetchStreams), files, func(ctx context.Context, f File) error {
		_, err := fetch(ctx, f.Repo, f.Name, log)
		return err
	})
	return cmp.Or(err, context.Cause(ctx))
}

// planned is the planned file at path, if Expect looked it up and it is not fetched yet.
func planned(path string) *plannedFile {
	plan.mu.Lock()
	defer plan.mu.Unlock()
	return plan.files[filepath.Clean(path)]
}

// planWrote sets the bytes of the planned file f written so far.
func planWrote(f *plannedFile, n int64) {
	plan.mu.Lock()
	f.written = n
	plan.mu.Unlock()
}

// planNow is the bytes of the planned files done and in all.
func planNow() (done, total int64) {
	plan.mu.Lock()
	defer plan.mu.Unlock()
	done, total = plan.finished, plan.finished
	for _, f := range plan.files {
		done += min(f.written, f.size)
		total += f.size
	}
	return done, total
}

// planFinish counts the file at path, now here, as done; when no planned file is left, the next
// Expect starts a new sum.
func planFinish(path string) {
	plan.mu.Lock()
	defer plan.mu.Unlock()
	p := filepath.Clean(path)
	f, ok := plan.files[p]
	if !ok {
		return
	}
	delete(plan.files, p)
	plan.finished += f.size
	if len(plan.files) == 0 {
		plan.finished = 0
	}
}

// fileSize is the size of a file of repo: the one the lock of the first source that names it
// says, else Hugging Face's from a HEAD request (X-Linked-Size, which a redirect to the CDN
// carries).
func fileSize(ctx context.Context, repo, name string) (int64, bool) {
	base, _, _ := strings.Cut(repo, "@")
	commit := lockedCommit(ctx, repo)
	for _, s := range shared.Sources() {
		if l, err := shared.ReadLock(ctx, s, base); err == nil && (commit == "" || l.Commit == commit) {
			if f, ok := l.Files[name]; ok {
				return f.Size, true
			}
		}
	}
	if !shared.HuggingFaceAt(ctx) {
		return 0, false
	}
	if commit != "" {
		repo = base + "@" + commit
	}
	return hfSize(ctx, repo, name)
}

// headClient asks without following redirects: the size is on the Hub's answer.
var headClient = &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}

func hfSize(ctx context.Context, repo, name string) (int64, bool) {
	repo, rev, _ := strings.Cut(repo, "@")
	req, err := http.NewRequestWithContext(ctx, http.MethodHead, hubURL+repo+"/resolve/"+cmp.Or(rev, "main")+"/"+name, nil)
	if err != nil {
		return 0, false
	}
	if tok := hfToken(); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := headClient.Do(req)
	if err != nil {
		return 0, false
	}
	resp.Body.Close()
	if resp.StatusCode >= 400 {
		return 0, false
	}
	if n, err := strconv.ParseInt(resp.Header.Get("X-Linked-Size"), 10, 64); err == nil {
		return n, true
	}
	if resp.StatusCode == http.StatusOK && resp.ContentLength >= 0 {
		return resp.ContentLength, true
	}
	return 0, false
}
