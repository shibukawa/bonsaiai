package service

import (
	"errors"
	"testing"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/store"
)

func TestTasks(t *testing.T) {
	f := newFixture(t)
	it := f.item("Cart", 3)
	a := must[model.Task](t)(f.svc.CreateTask(f.dev, it.ID, TaskInput{Title: " Handler ", Remaining: 4}))
	b := must[model.Task](t)(f.svc.CreateTask(f.master, it.ID, TaskInput{Title: "Page", Remaining: 6}))
	if a.Title != "Handler" || a.ItemID != it.ID {
		t.Fatalf("CreateTask = %+v", a)
	}

	done := true
	got := must[model.Task](t)(f.svc.UpdateTask(f.dev, a.ID, TaskPatch{Done: &done}))
	if !got.Done || got.Remaining != 0 {
		t.Fatalf("a task marked done: %+v", got)
	}
	two := 2
	_, err := f.svc.UpdateTask(f.dev, a.ID, TaskPatch{Done: &done, Remaining: &two})
	wantInvalid(t, err, "remaining")
	notDone := false
	got = must[model.Task](t)(f.svc.UpdateTask(f.dev, a.ID, TaskPatch{Done: &notDone, Remaining: &two}))
	if got.Done || got.Remaining != 2 {
		t.Fatalf("a task reopened: %+v", got)
	}

	if err := f.svc.DeleteTask(f.dev, b.ID); err != nil {
		t.Fatal(err)
	}
	list := must[[]model.Task](t)(f.svc.Tasks(f.viewer, it.ID))
	if len(list) != 1 || list[0].ID != a.ID {
		t.Fatalf("Tasks = %+v", list)
	}
	if err := f.svc.DeleteTask(f.dev, b.ID); !errors.Is(err, store.ErrNotFound) {
		t.Fatalf("deleting a task twice: err = %v", err)
	}
}

func TestTaskRules(t *testing.T) {
	f := newFixture(t)
	it := f.item("Cart", 3)
	_, err := f.svc.CreateTask(f.dev, it.ID, TaskInput{Title: "", Remaining: 1})
	wantInvalid(t, err, "title")
	_, err = f.svc.CreateTask(f.dev, it.ID, TaskInput{Title: "x", Remaining: -1})
	wantInvalid(t, err, "remaining")
	_, err = f.svc.CreateTask(f.viewer, it.ID, TaskInput{Title: "x"})
	wantForbidden(t, err)
	_, err = f.svc.Tasks(f.viewer, 999)
	if !errors.Is(err, store.ErrNotFound) {
		t.Fatalf("tasks of a missing item: err = %v", err)
	}
	must[model.Item](t)(f.svc.DeleteItem(f.owner, it.ID))
	_, err = f.svc.CreateTask(f.dev, it.ID, TaskInput{Title: "x"})
	wantConflict(t, err)
}
