package store

import (
	"errors"
	"testing"
	"time"

	"example.com/scrum/internal/model"
)

var t0 = time.Date(2025, 3, 3, 9, 0, 0, 0, time.UTC)

func mustProduct(t *testing.T, m *Memory, name string) model.Product {
	t.Helper()
	p, err := m.CreateProduct(model.Product{Name: name, CreatedAt: t0})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func mustItem(t *testing.T, m *Memory, productID int64, title string) model.Item {
	t.Helper()
	it, err := m.CreateItem(model.Item{ProductID: productID, Title: title, Kind: model.KindStory,
		Status: model.StatusNew, Labels: []string{"ui"}})
	if err != nil {
		t.Fatal(err)
	}
	return it
}

func TestUsers(t *testing.T) {
	m := NewMemory()
	ana, err := m.CreateUser(model.User{Name: "Ana", Email: " Ana@Example.com", Role: model.RoleDeveloper})
	if err != nil {
		t.Fatal(err)
	}
	if ana.ID != 1 || ana.Email != "ana@example.com" {
		t.Fatalf("CreateUser = %+v", ana)
	}
	if _, err := m.CreateUser(model.User{Name: "Other Ana", Email: "ana@example.com"}); !errors.Is(err, ErrDuplicate) {
		t.Fatalf("a second user with the same email: err = %v, want ErrDuplicate", err)
	}
	got, err := m.UserByEmail("ANA@example.com")
	if err != nil || got.ID != ana.ID {
		t.Fatalf("UserByEmail = %+v, %v", got, err)
	}
	if _, err := m.User(99); !errors.Is(err, ErrNotFound) {
		t.Fatalf("User(99): err = %v, want ErrNotFound", err)
	}
	if _, err := m.UserByEmail("bob@example.com"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("UserByEmail of a stranger: err = %v, want ErrNotFound", err)
	}
	if n := len(m.Users()); n != 1 {
		t.Fatalf("len(Users()) = %d, want 1", n)
	}
}

func TestItemsAreCopies(t *testing.T) {
	m := NewMemory()
	p := mustProduct(t, m, "Shop")
	it := mustItem(t, m, p.ID, "Cart")
	it.Labels[0] = "changed"
	stored, err := m.Item(it.ID)
	if err != nil {
		t.Fatal(err)
	}
	if stored.Labels[0] != "ui" {
		t.Fatalf("changing a returned item changed the stored one: %q", stored.Labels)
	}
	list := m.Items(p.ID)
	list[0].Labels[0] = "changed"
	if again, _ := m.Item(it.ID); again.Labels[0] != "ui" {
		t.Fatalf("changing a listed item changed the stored one: %q", again.Labels)
	}
}

func TestItemsOfAProductInIDOrder(t *testing.T) {
	m := NewMemory()
	a := mustProduct(t, m, "A")
	b := mustProduct(t, m, "B")
	for _, title := range []string{"one", "two", "three"} {
		mustItem(t, m, a.ID, title)
		mustItem(t, m, b.ID, title)
	}
	items := m.Items(a.ID)
	if len(items) != 3 {
		t.Fatalf("len(Items(a)) = %d, want 3", len(items))
	}
	for i := 1; i < len(items); i++ {
		if items[i].ID <= items[i-1].ID || items[i].ProductID != a.ID {
			t.Fatalf("Items(a) = %+v", items)
		}
	}
	if _, err := m.CreateItem(model.Item{ProductID: 42, Title: "orphan"}); !errors.Is(err, ErrNotFound) {
		t.Fatalf("an item of no product: err = %v, want ErrNotFound", err)
	}
}

func TestUpdateItemsAllOrNothing(t *testing.T) {
	m := NewMemory()
	p := mustProduct(t, m, "Shop")
	it := mustItem(t, m, p.ID, "Cart")
	it.Rank = 7
	err := m.UpdateItems([]model.Item{it, {ID: 99, ProductID: p.ID}})
	if !errors.Is(err, ErrNotFound) {
		t.Fatalf("UpdateItems with a missing item: err = %v", err)
	}
	if stored, _ := m.Item(it.ID); stored.Rank != 0 {
		t.Fatalf("a failed UpdateItems changed item %d", it.ID)
	}
	if err := m.UpdateItems([]model.Item{it}); err != nil {
		t.Fatal(err)
	}
	if stored, _ := m.Item(it.ID); stored.Rank != 7 {
		t.Fatalf("Rank = %d after UpdateItems, want 7", stored.Rank)
	}
}

func TestDeleteProductCascades(t *testing.T) {
	m := NewMemory()
	p := mustProduct(t, m, "Shop")
	keep := mustProduct(t, m, "Blog")
	it := mustItem(t, m, p.ID, "Cart")
	kept := mustItem(t, m, keep.ID, "Posts")
	task, _ := m.CreateTask(model.Task{ItemID: it.ID, Title: "API"})
	if _, err := m.CreateComment(model.Comment{ItemID: it.ID, Body: "hi"}); err != nil {
		t.Fatal(err)
	}
	if err := m.AddChange(model.Change{ItemID: it.ID, From: model.StatusNew, To: model.StatusReady, At: t0}); err != nil {
		t.Fatal(err)
	}
	sp, _ := m.CreateSprint(model.Sprint{ProductID: p.ID, Name: "S1"})

	if err := m.DeleteProduct(p.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Item(it.ID); !errors.Is(err, ErrNotFound) {
		t.Error("the product's item is still there")
	}
	if _, err := m.Task(task.ID); !errors.Is(err, ErrNotFound) {
		t.Error("the item's task is still there")
	}
	if _, err := m.Sprint(sp.ID); !errors.Is(err, ErrNotFound) {
		t.Error("the product's sprint is still there")
	}
	if len(m.Comments(it.ID)) != 0 || len(m.Changes(it.ID)) != 0 {
		t.Error("the item's comments or changes are still there")
	}
	if _, err := m.Item(kept.ID); err != nil {
		t.Errorf("another product's item went too: %v", err)
	}
	if err := m.DeleteProduct(p.ID); !errors.Is(err, ErrNotFound) {
		t.Errorf("deleting it again: err = %v, want ErrNotFound", err)
	}
}

func TestTasksAndComments(t *testing.T) {
	m := NewMemory()
	p := mustProduct(t, m, "Shop")
	it := mustItem(t, m, p.ID, "Cart")
	a, _ := m.CreateTask(model.Task{ItemID: it.ID, Title: "a", Remaining: 3})
	b, _ := m.CreateTask(model.Task{ItemID: it.ID, Title: "b", Remaining: 5})
	a.Done, a.Remaining = true, 0
	if err := m.UpdateTask(a); err != nil {
		t.Fatal(err)
	}
	if err := m.DeleteTask(b.ID); err != nil {
		t.Fatal(err)
	}
	tasks := m.Tasks(it.ID)
	if len(tasks) != 1 || !tasks[0].Done {
		t.Fatalf("Tasks = %+v", tasks)
	}
	if _, err := m.CreateTask(model.Task{ItemID: 99, Title: "x"}); !errors.Is(err, ErrNotFound) {
		t.Fatalf("a task of no item: err = %v", err)
	}
	for _, body := range []string{"first", "second"} {
		if _, err := m.CreateComment(model.Comment{ItemID: it.ID, Body: body}); err != nil {
			t.Fatal(err)
		}
	}
	if c := m.Comments(it.ID); len(c) != 2 || c[0].Body != "first" {
		t.Fatalf("Comments = %+v", c)
	}
}

func TestSprints(t *testing.T) {
	m := NewMemory()
	p := mustProduct(t, m, "Shop")
	s, err := m.CreateSprint(model.Sprint{ProductID: p.ID, Name: "S1", State: model.SprintPlanned})
	if err != nil {
		t.Fatal(err)
	}
	s.State = model.SprintActive
	if err := m.UpdateSprint(s); err != nil {
		t.Fatal(err)
	}
	if got := m.Sprints(p.ID); len(got) != 1 || got[0].State != model.SprintActive {
		t.Fatalf("Sprints = %+v", got)
	}
	if err := m.UpdateSprint(model.Sprint{ID: 9}); !errors.Is(err, ErrNotFound) {
		t.Fatalf("UpdateSprint of a missing sprint: err = %v", err)
	}
}
