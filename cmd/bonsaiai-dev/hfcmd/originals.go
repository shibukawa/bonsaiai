package hfcmd

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/chat"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// originalMax is the largest file of a model's own repositories that goes beside its
// conversions: the configurations, the chat templates and the tokenizers (Gemma 4's
// tokenizer.json, 32 MB, the largest), not the weights.
const originalMax = 48 << 20

// weightExts are the extensions of the files of weights, which never go (the conversions are
// made from them; a run reads the conversions).
var weightExts = []string{".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".h5", ".msgpack", ".npz", ".pkl", ".tflite", ".mlmodel"}

// smallOriginal reports whether name, of size bytes, of a model's own repository goes beside its
// conversions on Hugging Face: a small file that is not weights.
func smallOriginal(name string, size int64) bool {
	if size > originalMax || name == shared.LockName || strings.HasPrefix(path.Base(name), ".") {
		return false
	}
	ext := strings.ToLower(path.Ext(name))
	return !slices.Contains(weightExts, ext)
}

// stageOriginals puts in dir/original/OWNER/NAME the small files (smallOriginal) of the
// repositories model m is converted from (chat.OriginalRepos) as the layers hold them, and a
// bonsaiai-lock.json of them: what a run reads beside the conversions (config.json, the chat
// template), so that it runs from the repository on Hugging Face alone, none of the model's own
// repositories read. Each repository's files are of one commit: the first layer whose lock is
// of the commit the definitions pin (commit, for m's own repository; any for those of with). It
// returns the repositories staged, and the files of each.
func stageOriginals(ctx context.Context, ls []shared.Source, m chat.Model, commit, dir string, log io.Writer) (map[string][]string, error) {
	out := map[string][]string{}
	for _, repo := range chat.OriginalRepos(m) {
		want := ""
		if repo == m.Repo {
			want = commit
		}
		var lock shared.Lock
		var from shared.Source
		found := false
		for _, s := range ls {
			l, err := shared.ReadLock(ctx, s, repo)
			if errors.Is(err, shared.ErrNotFound) {
				continue
			}
			if err != nil {
				return nil, err
			}
			if l.Commit == "" || want != "" && l.Commit != want {
				continue
			}
			lock, from, found = l, s, true
			break
		}
		if !found {
			fmt.Fprintf(log, "%s: no layer holds %s's files of %s: a run reads them from %s\n", m.Name, repo, cmp.Or(want, "a commit"), repo)
			continue
		}
		small := shared.Lock{Repo: repo, Commit: lock.Commit, Files: map[string]shared.LockedFile{}}
		var names []string
		for name, f := range lock.Files {
			if smallOriginal(name, f.Size) {
				names = append(names, name)
			}
		}
		sort.Strings(names)
		for _, name := range names {
			f := lock.Files[name]
			dst := filepath.Join(dir, "original", filepath.FromSlash(repo), filepath.FromSlash(name))
			if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
				return nil, err
			}
			if sum, err := shared.FileSHA256(dst); err != nil || sum != f.SHA256 {
				if _, err := from.Store.Get(ctx, shared.OriginalKey(repo, name), dst, nil); err != nil {
					return nil, fmt.Errorf("%s/%s from %s: %w", repo, name, from, err)
				}
				if sum, err := shared.FileSHA256(dst); err != nil || sum != f.SHA256 {
					os.Remove(dst)
					return nil, fmt.Errorf("%s/%s from %s: SHA-256 %s, not the %s of its lock (%v)", repo, name, from, sum, f.SHA256, err)
				}
			}
			small.Files[name] = f
		}
		if len(names) == 0 {
			continue
		}
		small.Format, small.Updated = shared.LockFormat, time.Now().UTC()
		b, err := json.MarshalIndent(small, "", "  ")
		if err != nil {
			return nil, err
		}
		if err := os.WriteFile(filepath.Join(dir, "original", filepath.FromSlash(repo), shared.LockName), append(b, '\n'), 0o644); err != nil {
			return nil, err
		}
		fmt.Fprintf(log, "  original/%s: %d files of %s from %s (%s)\n", repo, len(names), short(lock.Commit), from, strings.Join(names, ", "))
		out[repo] = names
	}
	return out, nil
}
