package main

import (
	"log/slog"
	"sync"

	"example.com/scrum/internal/store"
)

// fileStore is the memory store and the file it is kept in.
type fileStore struct {
	mem  *store.Memory
	path string // "" for none

	mu sync.Mutex // one save at a time
}

// openStore loads the store kept in path, or returns an empty one for "".
func openStore(path string) (*fileStore, error) {
	if path == "" {
		return &fileStore{mem: store.NewMemory()}, nil
	}
	mem, err := store.LoadFile(path)
	if err != nil {
		return nil, err
	}
	return &fileStore{mem: mem, path: path}, nil
}

// flush writes the store to its file, if it has one.
func (fs *fileStore) flush() error {
	if fs.path == "" {
		return nil
	}
	fs.mu.Lock()
	defer fs.mu.Unlock()
	return store.SaveFile(fs.mem, fs.path)
}

// save writes the store to its file, logging a failure: the change is in memory and the
// next save may succeed.
func (fs *fileStore) save(log *slog.Logger) {
	if err := fs.flush(); err != nil {
		log.Error("save failed", "path", fs.path, "err", err)
	}
}
