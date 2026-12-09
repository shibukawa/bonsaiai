package store

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/syncx"
)

// The files of an entry that are here already are not downloaded (docs/design/distribution.md):
// before an entry is fetched, each of its files is looked for, by its SHA-256, among the entries
// here that its folder is beside (held), and one found is linked into the entry being made. A
// version raised then downloads the files that changed, and an export that has parts of another
// (Anima-Aesthetic has Anima-Turbo's text encoder and VAE) those that are its own; the files
// they have in common are one file on the disk.

// LinkLeast is the size from which a file here is taken as a hard link; a smaller one is copied.
// The large files of an export (weights, programs) are never written in place (cache.Clone
// replaces a file by renaming another over it, which leaves the other names of the file as they
// were), and the room is theirs; a small one (a manifest, a record) costs nothing to copy and
// may be written again by what reads the export.
const LinkLeast = 1 << 20

// held are the files of the entries here that a file of an entry being made may be taken from,
// by their SHA-256: what their entry.json says, checked when a file is taken (take).
type held struct {
	bySum map[string][]heldFile
}

// heldFile is a file of an entry here: its path, its size by the entry.json, and the entry's
// folder.
type heldFile struct {
	path string
	size int64
	of   string
}

// heldBeside lists the files of the entries beside dst: dst itself (the entry of that name here,
// which the one fetched replaces: another version of it), then the folders next to it that have
// an entry.json (the version of before under another name, another export of the same parts),
// in the order of their names.
func heldBeside(dst string) *held {
	h := &held{bySum: map[string][]heldFile{}}
	add := func(dir string) {
		e, err := ReadEntry(dir)
		if err != nil {
			return
		}
		for _, f := range e.Files {
			h.bySum[f.SHA256] = append(h.bySum[f.SHA256], heldFile{filepath.Join(dir, filepath.FromSlash(f.Path)), f.Size, dir})
		}
	}
	add(dst)
	des, err := os.ReadDir(filepath.Dir(dst))
	if err != nil {
		return h
	}
	for _, de := range des {
		if !de.IsDir() || de.Name() == filepath.Base(dst) || strings.HasSuffix(de.Name(), ".part") {
			continue
		}
		add(filepath.Join(filepath.Dir(dst), de.Name()))
	}
	return h
}

// take puts at p (of an entry being made) the file here that has f's size and SHA-256, and
// returns the folder of the entry it is of; "" when none has. A file of LinkLeast or more is a
// hard link where the file system makes one, else (and a smaller file) a copy. The file is read
// and its SHA-256 checked whatever its entry.json says: one changed since is not taken.
func (h *held) take(ctx context.Context, f File, p string) string {
	for _, c := range h.bySum[f.SHA256] {
		if c.size != f.Size || ctx.Err() != nil {
			continue
		}
		fi, err := os.Lstat(c.path) // a file itself, not a link to one elsewhere
		if err != nil || !fi.Mode().IsRegular() || fi.Size() != f.Size {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return ""
		}
		os.Remove(p)
		if f.Size >= LinkLeast && os.Link(c.path, p) == nil {
			if sum, err := sumOf(ctx, p); err == nil && sum == f.SHA256 {
				return c.of
			}
			os.Remove(p)
			continue
		}
		if copyChecked(ctx, c.path, p, f.SHA256) == nil {
			return c.of
		}
		os.Remove(p)
	}
	return ""
}

// sumOf is FileSHA256 that ends with ctx.
func sumOf(ctx context.Context, p string) (string, error) {
	f, err := os.Open(p)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(&counter{w: h, ctx: ctx}, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// copyChecked copies src to dst, a new file, and checks that its SHA-256 is sum.
func copyChecked(ctx context.Context, src, dst, sum string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644) // never over a link
	if err != nil {
		return err
	}
	h := sha256.New()
	_, err = io.Copy(&counter{w: io.MultiWriter(out, h), ctx: ctx}, in)
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != sum {
		return fmt.Errorf("store: %s has the SHA-256 %s, not %s", src, got, sum)
	}
	return nil
}

// prepare makes part (dst.part) ready for the files of e and returns those still to fetch, by
// their indices in e.Files, in order:
//
//   - what part holds that is no file of e goes (a file of another entry; not a download of one
//     of e's files that was cut off, FILE.part, nor a pack and its runs, packName), and a file
//     of e that is whole there stays: after a reboot a file can keep its size with other bytes
//     (two banks of an export for AMD's NPU of 164 files, 2026-11-16), so it is checked again
//   - a file that is here already, in dst or beside it (heldBeside), is linked or copied in
//     (take)
//
// The files are read FetchStreams at a time. What was taken is said on log.
func prepare(ctx context.Context, e Entry, dst, part string, log io.Writer) ([]int, error) {
	if err := os.MkdirAll(part, 0o755); err != nil {
		return nil, err
	}
	known := filesByPath(e.Files)
	var dirs []string
	filepath.WalkDir(part, func(p string, d fs.DirEntry, err error) error {
		if err != nil || p == part {
			return nil
		}
		rel, _ := filepath.Rel(part, p)
		rel = filepath.ToSlash(rel)
		if d.IsDir() {
			dirs = append(dirs, p)
			return nil
		}
		if strings.HasPrefix(rel, packName) {
			return nil
		}
		if _, ok := known[rel]; ok && d.Type().IsRegular() {
			return nil
		}
		if of, ok := strings.CutSuffix(rel, ".part"); ok && d.Type().IsRegular() {
			if _, ok := known[of]; ok {
				return nil
			}
		}
		os.Remove(p)
		return nil
	})
	// the folders that held only such files, the deepest first
	for _, d := range slices.Backward(dirs) {
		os.Remove(d)
	}
	h := heldBeside(dst)
	var mu sync.Mutex
	var need []int
	from := map[string]int64{} // the bytes taken, by the folder of the entry they are of
	err := syncx.ForEachIndex(ctx, FetchStreams, len(e.Files), func(ctx context.Context, i int) error {
		f := e.Files[i]
		p := filepath.Join(part, filepath.FromSlash(f.Path))
		if fi, err := os.Lstat(p); err == nil {
			if fi.Mode().IsRegular() && fi.Size() == f.Size {
				if sum, err := sumOf(ctx, p); err == nil && sum == f.SHA256 {
					return nil
				}
			}
			os.RemoveAll(p)
		}
		of := h.take(ctx, f, p)
		mu.Lock()
		if of == "" {
			need = append(need, i)
		} else {
			from[of] += f.Size
		}
		mu.Unlock()
		return ctx.Err()
	})
	if err != nil {
		return nil, err
	}
	sort.Ints(need)
	if len(from) > 0 && log != nil {
		var names []string
		var n int64
		for d, b := range from {
			names = append(names, filepath.Base(d))
			n += b
		}
		sort.Strings(names)
		fmt.Fprintf(log, "%s: %.2f GB of its %.2f GB are here already (%s): not downloaded\n",
			filepath.Base(dst), float64(n)/1e9, float64(e.Bytes())/1e9, strings.Join(names, ", "))
	}
	return need, nil
}
