package store

import (
	"os"
	"path/filepath"
	"testing"

	"example.com/scrum/internal/model"
)

func TestSaveAndLoad(t *testing.T) {
	m := NewMemory()
	u, _ := m.CreateUser(model.User{Name: "Ana", Email: "ana@example.com", Role: model.RoleProductOwner, CreatedAt: t0})
	p := mustProduct(t, m, "Shop")
	it := mustItem(t, m, p.ID, "Cart")
	sp, _ := m.CreateSprint(model.Sprint{ProductID: p.ID, Name: "S1", State: model.SprintPlanned,
		Start: model.DateOf(t0), End: model.DateOf(t0).AddDays(9), Capacity: 10})
	m.CreateTask(model.Task{ItemID: it.ID, Title: "API", Remaining: 4})
	m.CreateComment(model.Comment{ItemID: it.ID, AuthorID: u.ID, Body: "looks good", CreatedAt: t0})
	m.AddChange(model.Change{ItemID: it.ID, From: model.StatusNew, To: model.StatusReady, At: t0})

	path := filepath.Join(t.TempDir(), "scrum.json")
	if err := SaveFile(m, path); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	if got, _ := loaded.UserByEmail("ana@example.com"); got != u {
		t.Errorf("user = %+v, want %+v", got, u)
	}
	if got, _ := loaded.Item(it.ID); got.Title != "Cart" || len(got.Labels) != 1 {
		t.Errorf("item = %+v", got)
	}
	if got, _ := loaded.Sprint(sp.ID); got != sp {
		t.Errorf("sprint = %+v, want %+v", got, sp)
	}
	if len(loaded.Tasks(it.ID)) != 1 || len(loaded.Comments(it.ID)) != 1 || len(loaded.Changes(it.ID)) != 1 {
		t.Error("tasks, comments or changes were lost")
	}
	// New records do not reuse the IDs of the saved ones.
	next, _ := loaded.CreateItem(model.Item{ProductID: p.ID, Title: "Checkout"})
	if next.ID != it.ID+1 {
		t.Errorf("the next item got ID %d, want %d", next.ID, it.ID+1)
	}
	if entries, _ := os.ReadDir(filepath.Dir(path)); len(entries) != 1 {
		t.Errorf("SaveFile left %d files behind, want 1", len(entries))
	}
}

func TestLoadMissingFile(t *testing.T) {
	m, err := LoadFile(filepath.Join(t.TempDir(), "none.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Users()) != 0 {
		t.Fatal("a missing file gave a store with users")
	}
}

func TestLoadBadFile(t *testing.T) {
	dir := t.TempDir()
	for name, content := range map[string]string{
		"garbage.json": "{not json",
		"version.json": `{"version": 99}`,
		"orphan.json":  `{"version": 1, "items": [{"id": 1, "product_id": 7}]}`,
	} {
		path := filepath.Join(dir, name)
		os.WriteFile(path, []byte(content), 0o644)
		if _, err := LoadFile(path); err == nil {
			t.Errorf("LoadFile(%s) took a bad file", name)
		}
	}
}
