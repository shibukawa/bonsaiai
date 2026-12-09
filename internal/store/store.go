// Package store reads and writes the sources models are looked for in (docs/cache-sharing-design.md 7):
// a folder (a mounted NAS, an external disk), an HTTP server (WebDAV to write, any server to
// read) or S3 (any endpoint: AWS, RustFS, Cloudflare R2, through tinygodriver's storage/s3,
// without the AWS SDK or the aws command). A Store holds objects by key, a slash-separated path;
// a Source (source.go) keeps in it the repositories' files with their locks (original.go) and
// what was converted (converted.go).
package store

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// ErrNotFound is a Store's error for a key it does not hold.
var ErrNotFound = errors.New("not there")

// Store is a place objects are read from and written to by key.
type Store interface {
	// String names the store for logs.
	String() string
	// Get writes the object to dst (through dst.part, which a Get cut off goes on from) and
	// returns its size. It reports progress to bar's function, if any, with the bytes so far and
	// the total.
	Get(ctx context.Context, key, dst string, bar func(done, total int64)) (int64, error)
	// Read returns a small object whole.
	Read(ctx context.Context, key string) ([]byte, error)
	// Has reports whether the object is there, and its size.
	Has(ctx context.Context, key string) (int64, bool, error)
	// Put writes the file src as the object, replacing one there.
	Put(ctx context.Context, key, src string) error
	// Write writes a small object.
	Write(ctx context.Context, key string, b []byte) error
	// List returns the keys under prefix ("a/b/"), all of them.
	List(ctx context.Context, prefix string) ([]string, error)
	// Delete removes the object; one not there is no error.
	Delete(ctx context.Context, key string) error
}

// Ranger is a Store that gets a span of an object: a file of a pack by its frame (File.Packed),
// without the rest of the pack.
type Ranger interface {
	// GetRange writes the n bytes of the object from offset to dst (through dst.part, which a
	// GetRange of the same span cut off goes on from). ErrNoRange when the store's server does
	// not serve spans.
	GetRange(ctx context.Context, key string, offset, n int64, dst string, bar func(done, total int64)) error
}

// ErrNoRange is a Ranger's error for a server that sends the whole object for a span of it.
var ErrNoRange = errors.New("the server does not serve a part of a file")

// SafeKey reports whether key is a relative slash path that stays inside the store.
func SafeKey(key string) bool {
	if key == "" || strings.HasPrefix(key, "/") || strings.Contains(key, "\\") || strings.Contains(key, ":") {
		return false
	}
	return !slices.Contains(strings.Split(key, "/"), "..") && !slices.Contains(strings.Split(key, "/"), "")
}

// Dir is a Store of a folder: the object of key is the file Root/key.
type Dir struct {
	Name, Root string
	// InPlace gets a file by linking to it where a hard link fails (another file system): a
	// symbolic link, never a copy. For a folder of this machine that stays (an application's
	// bundled models), not a mounted share.
	InPlace bool
}

func (d Dir) String() string { return fmt.Sprintf("%s (folder %s)", d.Name, d.Root) }

func (d Dir) file(key string) (string, error) {
	if !SafeKey(key) {
		return "", fmt.Errorf("store: %q is not a key inside %s", key, d)
	}
	return filepath.Join(d.Root, filepath.FromSlash(key)), nil
}

func (d Dir) Get(ctx context.Context, key, dst string, bar func(done, total int64)) (int64, error) {
	src, err := d.file(key)
	if err != nil {
		return 0, err
	}
	fi, err := os.Stat(src)
	if err != nil || !fi.Mode().IsRegular() {
		return 0, fmt.Errorf("store: %s: %s: %w", d.Name, key, ErrNotFound)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return 0, err
	}
	// the same file system: a hard link (the layer's files are never written in place)
	if os.Link(src, dst) == nil {
		return fi.Size(), nil
	}
	if d.InPlace {
		abs, err := filepath.Abs(src)
		if err != nil {
			return 0, err
		}
		if err := os.Symlink(abs, dst); err == nil {
			return fi.Size(), nil
		}
	}
	in, err := os.Open(src)
	if err != nil {
		return 0, err
	}
	defer in.Close()
	return copyTo(ctx, in, dst, 0, fi.Size(), bar)
}

// GetRange copies the n bytes of the file from offset.
func (d Dir) GetRange(ctx context.Context, key string, offset, n int64, dst string, bar func(done, total int64)) error {
	src, err := d.file(key)
	if err != nil {
		return err
	}
	fi, err := os.Stat(src)
	if err != nil || !fi.Mode().IsRegular() {
		return fmt.Errorf("store: %s: %s: %w", d.Name, key, ErrNotFound)
	}
	if offset < 0 || n <= 0 || offset+n > fi.Size() {
		return fmt.Errorf("store: %s: %s of %d bytes has no %d from %d", d.Name, key, fi.Size(), n, offset)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	have := spanHave(dst, n)
	return spanTo(ctx, io.NewSectionReader(in, offset+have, n-have), dst, have, n, bar)
}

func (d Dir) Read(_ context.Context, key string) ([]byte, error) {
	p, err := d.file(key)
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile(p)
	if errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("store: %s: %s: %w", d.Name, key, ErrNotFound)
	}
	return b, err
}

func (d Dir) Has(_ context.Context, key string) (int64, bool, error) {
	p, err := d.file(key)
	if err != nil {
		return 0, false, err
	}
	fi, err := os.Stat(p)
	if errors.Is(err, os.ErrNotExist) {
		return 0, false, nil
	}
	if err != nil {
		return 0, false, err
	}
	return fi.Size(), fi.Mode().IsRegular(), nil
}

// Put copies src through a temporary file of the folder and renames it into place, so that a
// reader never sees part of an object.
func (d Dir) Put(ctx context.Context, key, src string) error {
	p, err := d.file(key)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	in, err := openSource(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp, err := os.CreateTemp(filepath.Dir(p), ".put-*")
	if err != nil {
		return err
	}
	tmp.Close()
	os.Remove(tmp.Name())
	if _, err := copyTo(ctx, in, tmp.Name(), 0, -1, nil); err != nil {
		os.Remove(tmp.Name())
		os.Remove(tmp.Name() + ".part")
		return err
	}
	return replace(tmp.Name(), p)
}

// Copy makes the object from the object to as well: a hard link where it can (the folder's
// files are never written in place: Put renames a new file over one), else a copy through Put.
func (d Dir) Copy(ctx context.Context, from, to string) error {
	src, err := d.file(from)
	if err != nil {
		return err
	}
	dst, err := d.file(to)
	if err != nil {
		return err
	}
	if fi, err := os.Stat(src); err != nil || !fi.Mode().IsRegular() {
		return fmt.Errorf("store: %s: %s: %w", d.Name, from, ErrNotFound)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(dst), ".put-*")
	if err != nil {
		return err
	}
	tmp.Close()
	os.Remove(tmp.Name())
	if os.Link(src, tmp.Name()) == nil {
		return replace(tmp.Name(), dst)
	}
	return d.Put(ctx, to, src)
}

func (d Dir) Write(_ context.Context, key string, b []byte) error {
	p, err := d.file(key)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(p), ".put-*")
	if err != nil {
		return err
	}
	_, err = tmp.Write(b)
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(tmp.Name())
		return err
	}
	return replace(tmp.Name(), p)
}

func (d Dir) List(ctx context.Context, prefix string) ([]string, error) {
	ls, err := d.list(prefix, false)
	return keysOf(ls), err
}

// listAll is List with the temporary files of writes (.put-) too, and when each was last
// changed (Clean).
func (d Dir) listAll(_ context.Context, prefix string) ([]listed, error) {
	return d.list(prefix, true)
}

// removeEmpty removes the folder dir if nothing is in it.
func (d Dir) removeEmpty(_ context.Context, dir string) bool {
	p, err := d.file(dir)
	return err == nil && os.Remove(p) == nil
}

func (d Dir) list(prefix string, all bool) ([]listed, error) {
	root := d.Root
	if prefix != "" {
		if !SafeKey(strings.TrimSuffix(prefix, "/")) {
			return nil, fmt.Errorf("store: %q is not a prefix inside %s", prefix, d)
		}
		root = filepath.Join(d.Root, filepath.FromSlash(prefix))
	}
	var keys []listed
	err := filepath.WalkDir(root, func(p string, e os.DirEntry, err error) error {
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return nil
			}
			return err
		}
		if e.Type().IsRegular() && (all || !strings.HasPrefix(e.Name(), ".put-")) {
			rel, _ := filepath.Rel(d.Root, p)
			var mod time.Time
			if fi, err := e.Info(); err == nil {
				mod = fi.ModTime()
			}
			keys = append(keys, listed{filepath.ToSlash(rel), mod})
		}
		return nil
	})
	return keys, err
}

func (d Dir) Delete(_ context.Context, key string) error {
	p, err := d.file(key)
	if err != nil {
		return err
	}
	if err := whileHeld(func() error { return os.Remove(p) }); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	removeEmpty(filepath.Dir(p), filepath.Clean(d.Root))
	return nil
}

// copyTo writes r to dst through dst.part, from offset have (what dst.part holds already), and
// renames it into place. total < 0 is not known.
func copyTo(ctx context.Context, r io.Reader, dst string, have, total int64, bar func(done, total int64)) (int64, error) {
	part := dst + ".part"
	flags := os.O_CREATE | os.O_WRONLY | os.O_TRUNC
	if have > 0 {
		flags = os.O_CREATE | os.O_WRONLY | os.O_APPEND
	}
	f, err := os.OpenFile(part, flags, 0o644)
	if err != nil {
		return 0, err
	}
	w := &counter{w: f, n: have, total: total, bar: bar, ctx: ctx}
	_, err = io.Copy(w, r)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return w.n, err
	}
	return w.n, replace(part, dst)
}

// spanHave is how much of a span of n bytes dst.part holds from a GetRange cut off (none of one
// that holds more than the span).
func spanHave(dst string, n int64) int64 {
	fi, err := os.Stat(dst + ".part")
	if err != nil {
		return 0
	}
	if fi.Size() > n {
		os.Remove(dst + ".part")
		return 0
	}
	return fi.Size()
}

// spanTo is copyTo for a span of n bytes, r being those from have on: what r has past the span
// is not read, and an r that ends before it without an error (the object is shorter than the
// span) is an error that is not tried again.
func spanTo(ctx context.Context, r io.Reader, dst string, have, n int64, bar func(done, total int64)) error {
	part := dst + ".part"
	flags := os.O_CREATE | os.O_WRONLY | os.O_TRUNC
	if have > 0 {
		flags = os.O_CREATE | os.O_WRONLY | os.O_APPEND
	}
	f, err := os.OpenFile(part, flags, 0o644)
	if err != nil {
		return err
	}
	w := &counter{w: f, n: have, total: n, bar: bar, ctx: ctx}
	_, err = io.Copy(w, io.LimitReader(r, n-have))
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	if w.n != n {
		os.Remove(part)
		return fmt.Errorf("store: %s: %d of the %d bytes asked for", filepath.Base(dst), w.n, n)
	}
	return replace(part, dst)
}

type counter struct {
	w        io.Writer
	n, total int64
	bar      func(done, total int64)
	ctx      context.Context
}

func (c *counter) Write(b []byte) (int, error) {
	if err := c.ctx.Err(); err != nil {
		return 0, err
	}
	n, err := c.w.Write(b)
	c.n += int64(n)
	if c.bar != nil {
		c.bar(c.n, c.total)
	}
	return n, err
}

// FileSHA256 is the SHA-256 of a file, in lower-case hex.
func FileSHA256(p string) (string, error) {
	f, err := os.Open(p)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// Join joins key parts with slashes.
func Join(elem ...string) string { return path.Join(elem...) }

// removeEmpty removes dir and the folders above it up to root while they are empty.
func removeEmpty(dir, root string) {
	for dir != root && strings.HasPrefix(dir, root) {
		if os.Remove(dir) != nil {
			return
		}
		dir = filepath.Dir(dir)
	}
}
