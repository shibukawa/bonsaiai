package cache

import (
	"os"
	"path/filepath"
)

// The marks of what is whole (NAME.done, written last): those that hold a path hold it relative
// to the mark's directory, so that a directory copied to another machine or mounted elsewhere
// still finds its programs (docs/cache-sharing-design.md 2).

// Finishing, when not nil, is called with what WriteDone is to mark whole, before the mark is
// written (internal/llm: the build record of the Core AI export it is or is in).
var Finishing func(path string) error

// WriteDone writes the mark done that says path is whole.
func WriteDone(done, path string) error {
	if Finishing != nil {
		if err := Finishing(path); err != nil {
			return err
		}
	}
	rel := path
	if r, err := filepath.Rel(filepath.Dir(done), path); err == nil && filepath.IsLocal(r) {
		rel = filepath.ToSlash(r)
	}
	return os.WriteFile(done, []byte(rel), 0o644)
}

// ReadDone reads the mark done: the path it holds, relative to the mark's directory. A mark of
// an earlier bonsaiai holds an absolute path; when that is not there (the directory was moved),
// the same name beside the mark is taken.
func ReadDone(done string) (string, bool) {
	b, err := os.ReadFile(done)
	if err != nil {
		return "", false
	}
	p := string(b)
	if p == "" {
		return "", false
	}
	if !filepath.IsAbs(p) {
		return filepath.Join(filepath.Dir(done), filepath.FromSlash(p)), true
	}
	if _, err := os.Stat(p); err == nil {
		return p, true
	}
	near := filepath.Join(filepath.Dir(done), filepath.Base(p))
	if _, err := os.Stat(near); err == nil {
		return near, true
	}
	return "", false
}
