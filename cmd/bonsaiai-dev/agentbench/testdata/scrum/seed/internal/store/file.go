package store

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"example.com/scrum/internal/model"
)

// snapshotVersion is the version of the file format SaveFile writes.
const snapshotVersion = 1

// Snapshot is every record of a Memory, in the form it is written to a file.
type Snapshot struct {
	Version  int              `json:"version"`
	NextIDs  map[string]int64 `json:"next_ids"`
	Users    []model.User     `json:"users"`
	Products []model.Product  `json:"products"`
	Items    []model.Item     `json:"items"`
	Sprints  []model.Sprint   `json:"sprints"`
	Tasks    []model.Task     `json:"tasks"`
	Comments []model.Comment  `json:"comments"`
	Changes  []model.Change   `json:"changes"`
}

// Snapshot returns a copy of every record.
func (m *Memory) Snapshot() Snapshot {
	m.mu.RLock()
	defer m.mu.RUnlock()
	s := Snapshot{
		Version:  snapshotVersion,
		NextIDs:  map[string]int64{},
		Users:    sortedValues(m.users, nil),
		Products: sortedValues(m.products, nil),
		Items:    sortedValues(m.items, nil),
		Sprints:  sortedValues(m.sprints, nil),
		Tasks:    sortedValues(m.tasks, nil),
		Comments: sortedValues(m.comments, nil),
		Changes:  []model.Change{},
	}
	for kind, id := range m.ids {
		s.NextIDs[kind] = id
	}
	for i := range s.Items {
		s.Items[i] = cloneItem(s.Items[i])
	}
	for _, it := range s.Items {
		s.Changes = append(s.Changes, m.changes[it.ID]...)
	}
	return s
}

// Restore returns a Memory that holds the records of a snapshot.
func Restore(s Snapshot) (*Memory, error) {
	if s.Version != snapshotVersion {
		return nil, fmt.Errorf("snapshot version %d, want %d", s.Version, snapshotVersion)
	}
	m := NewMemory()
	for kind, id := range s.NextIDs {
		m.ids.atLeast(kind, id)
	}
	for _, u := range s.Users {
		m.users[u.ID] = u
		m.ids.atLeast(kindUser, u.ID)
	}
	for _, p := range s.Products {
		m.products[p.ID] = p
		m.ids.atLeast(kindProduct, p.ID)
	}
	for _, it := range s.Items {
		if _, ok := m.products[it.ProductID]; !ok {
			return nil, fmt.Errorf("item %d: %w", it.ID, notFound(kindProduct, it.ProductID))
		}
		m.items[it.ID] = cloneItem(it)
		m.ids.atLeast(kindItem, it.ID)
	}
	for _, sp := range s.Sprints {
		m.sprints[sp.ID] = sp
		m.ids.atLeast(kindSprint, sp.ID)
	}
	for _, t := range s.Tasks {
		m.tasks[t.ID] = t
		m.ids.atLeast(kindTask, t.ID)
	}
	for _, c := range s.Comments {
		m.comments[c.ID] = c
		m.ids.atLeast(kindComment, c.ID)
	}
	for _, c := range s.Changes {
		m.changes[c.ItemID] = append(m.changes[c.ItemID], c)
	}
	return m, nil
}

// SaveFile writes every record of m to path as JSON. It writes a temporary file beside path
// and renames it, so that a reader never sees half a file.
func SaveFile(m *Memory, path string) error {
	b, err := json.MarshalIndent(m.Snapshot(), "", "  ")
	if err != nil {
		return fmt.Errorf("encode snapshot: %w", err)
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".*.tmp")
	if err != nil {
		return fmt.Errorf("save %s: %w", path, err)
	}
	defer os.Remove(tmp.Name()) // fails harmlessly once renamed
	if _, err := tmp.Write(append(b, '\n')); err != nil {
		tmp.Close()
		return fmt.Errorf("save %s: %w", path, err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("save %s: %w", path, err)
	}
	if err := os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("save %s: %w", path, err)
	}
	return nil
}

// LoadFile reads a file SaveFile wrote. A file that does not exist gives an empty store.
func LoadFile(path string) (*Memory, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return NewMemory(), nil
	}
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", path, err)
	}
	var s Snapshot
	if err := json.Unmarshal(b, &s); err != nil {
		return nil, fmt.Errorf("load %s: %w", path, err)
	}
	m, err := Restore(s)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", path, err)
	}
	return m, nil
}
