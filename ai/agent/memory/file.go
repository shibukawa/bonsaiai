package memory

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/shibukawa/bonsaiai/internal/envfile"
)

// File is a Store in a file of JSON lines that is only appended to: a note per line, and a line
// {"id": N, "forgotten": true} for each note forgotten, so that two processes writing it at once
// lose nothing. A line cut by a crash is skipped. The file is read once, when it is opened, and
// made (with its directory) at the first note.
type File struct {
	path  string
	mu    sync.Mutex
	notes []Note
	next  int
}

// line is a line of the file.
type line struct {
	Note
	Forgotten bool `json:"forgotten,omitempty"`
}

// OpenFile reads the notes of a file, which need not exist yet.
func OpenFile(path string) (*File, error) {
	f := &File{path: path, next: 1}
	r, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return f, nil
	}
	if err != nil {
		return nil, err
	}
	defer r.Close()
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	for sc.Scan() {
		var l line
		if json.Unmarshal(sc.Bytes(), &l) != nil || l.ID <= 0 {
			continue
		}
		f.next = max(f.next, l.ID+1)
		if l.Forgotten {
			f.notes = slices.DeleteFunc(f.notes, func(n Note) bool { return n.ID == l.ID })
		} else {
			f.notes = append(f.notes, l.Note)
		}
	}
	return f, sc.Err()
}

// Path is the file.
func (f *File) Path() string { return f.path }

// Notes are the live notes, the oldest first.
func (f *File) Notes(context.Context) ([]Note, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.notes), nil
}

// Add keeps a note; one that says what a live one says (letter case aside) is that one.
func (f *File) Add(_ context.Context, text string) (Note, error) {
	text, err := Clean(text)
	if err != nil {
		return Note{}, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, n := range f.notes {
		if strings.EqualFold(n.Text, text) {
			return n, nil
		}
	}
	n := Note{ID: f.next, Text: text, Time: time.Now().UTC().Truncate(time.Second)}
	if err := f.append(line{Note: n}); err != nil {
		return Note{}, err
	}
	f.next++
	f.notes = append(f.notes, n)
	return n, nil
}

// Forget drops the note id.
func (f *File) Forget(_ context.Context, id int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	i := slices.IndexFunc(f.notes, func(n Note) bool { return n.ID == id })
	if i < 0 {
		return fmt.Errorf("%w: %d", ErrNoNote, id)
	}
	if err := f.append(line{Note: Note{ID: id}, Forgotten: true}); err != nil {
		return err
	}
	f.notes = slices.Delete(f.notes, i, i+1)
	return nil
}

func (f *File) append(l line) error {
	if err := os.MkdirAll(filepath.Dir(f.path), 0o755); err != nil {
		return err
	}
	w, err := os.OpenFile(f.path, os.O_WRONLY|os.O_CREATE|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	b, _ := json.Marshal(l)
	_, err = w.Write(append(b, '\n'))
	if cerr := w.Close(); err == nil {
		err = cerr
	}
	return err
}

// Dir is Sets in a directory: the set NAME is the File NAME.jsonl.
type Dir string

// DefaultDir is where bonsaiai-chat agent keeps its sets: memory in the user's settings
// (~/.config/bonsaiai/memory, %LOCALAPPDATA%\bonsaiai\memory on Windows), which clearing the cache
// does not touch.
func DefaultDir() Dir {
	if d := envfile.UserDir(); d != "" {
		return Dir(filepath.Join(d, "memory"))
	}
	return ""
}

// Names are the sets of the directory, by name.
func (d Dir) Names(context.Context) ([]string, error) {
	entries, err := os.ReadDir(string(d))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	var names []string
	for _, e := range entries {
		if n, ok := strings.CutSuffix(e.Name(), ".jsonl"); ok && !e.IsDir() && ValidName(n) == nil {
			names = append(names, n)
		}
	}
	slices.Sort(names)
	return names, err
}

// Open is the set name.
func (d Dir) Open(_ context.Context, name string) (Store, error) {
	if err := ValidName(name); err != nil {
		return nil, err
	}
	if d == "" {
		return nil, errors.New("memory: no directory for the notes")
	}
	return OpenFile(filepath.Join(string(d), name+".jsonl"))
}

// ValidName says whether name can name a set: letters (of any script), digits, '-', '_' and
// '.', not first, at most 64 bytes.
func ValidName(name string) error {
	ok := name != "" && len(name) <= 64 && !strings.HasPrefix(name, ".")
	for _, r := range name {
		ok = ok && (unicode.IsLetter(r) || unicode.IsDigit(r) || r == '-' || r == '_' || r == '.')
	}
	if !ok {
		return fmt.Errorf("memory: %q cannot name a set (letters, digits, - _ and ., at most 64 bytes)", name)
	}
	return nil
}

// NameFor is the set a directory suggests: its base name, other characters made '-'.
func NameFor(dir string) string {
	var sb strings.Builder
	for _, r := range filepath.Base(filepath.Clean(dir)) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '-' || r == '_' || r == '.' {
			sb.WriteRune(r)
		} else {
			sb.WriteRune('-')
		}
	}
	n := strings.Trim(sb.String(), ".-_")
	for len(n) > 64 {
		_, size := utf8.DecodeLastRuneInString(n)
		n = n[:len(n)-size]
	}
	if ValidName(n) != nil {
		return "default"
	}
	return n
}
