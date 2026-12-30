package service

import (
	"testing"

	"example.com/scrum/internal/model"
)

func TestAddToSprint(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 10)
	a := f.ready("A", 5)
	b := f.ready("B", 5)
	c := f.ready("C", 1)

	got := must[model.Item](t)(f.svc.AddToSprint(f.master, sp.ID, a.ID))
	if got.SprintID != sp.ID {
		t.Fatalf("SprintID = %d, want %d", got.SprintID, sp.ID)
	}
	f.plan(sp, b) // exactly at capacity
	_, err := f.svc.AddToSprint(f.master, sp.ID, c.ID)
	wantConflict(t, err)
	_, err = f.svc.AddToSprint(f.master, sp.ID, a.ID)
	wantConflict(t, err)

	items := must[[]model.Item](t)(f.svc.SprintItems(f.viewer, sp.ID))
	if len(items) != 2 || items[0].ID != a.ID || items[1].ID != b.ID {
		t.Fatalf("SprintItems = %+v", items)
	}
}

func TestAddToSprintRules(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 20)
	other := f.sprint("S2", 20)
	fresh := f.item("New story", 3)
	planned := f.ready("Planned elsewhere", 3)
	f.plan(other, planned)
	blog := must[model.Product](t)(f.svc.CreateProduct(f.owner, ProductInput{Name: "Blog"}))
	foreign := must[model.Item](t)(f.svc.CreateItem(f.owner, blog.ID, ItemInput{Title: "Posts", Kind: model.KindChore}))
	foreign = must[model.Item](t)(f.svc.ChangeStatus(f.dev, foreign.ID, model.StatusReady))

	for name, id := range map[string]int64{"new": fresh.ID, "in another sprint": planned.ID, "of another product": foreign.ID} {
		if _, err := f.svc.AddToSprint(f.master, sp.ID, id); !IsConflict(err) {
			t.Errorf("an item %s: err = %v, want a conflict", name, err)
		}
	}
	ok := f.ready("OK", 2)
	_, err := f.svc.AddToSprint(f.dev, sp.ID, ok.ID)
	wantForbidden(t, err)

	must[model.Sprint](t)(f.svc.StartSprint(f.master, sp.ID))
	must[model.Sprint](t)(f.svc.CloseSprint(f.master, sp.ID))
	_, err = f.svc.AddToSprint(f.master, sp.ID, ok.ID)
	wantConflict(t, err)
}

func TestRemoveFromSprint(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 20)
	a := f.ready("A", 3)
	b := f.ready("B", 5)
	c := f.ready("C", 2)
	f.plan(sp, a, b)
	must[model.Sprint](t)(f.svc.StartSprint(f.master, sp.ID))
	f.status(b, model.StatusInProgress)

	got := must[model.Item](t)(f.svc.RemoveFromSprint(f.master, sp.ID, a.ID))
	if got.SprintID != 0 || got.Status != model.StatusReady {
		t.Fatalf("RemoveFromSprint = %+v", got)
	}
	_, err := f.svc.RemoveFromSprint(f.master, sp.ID, b.ID)
	wantConflict(t, err)
	_, err = f.svc.RemoveFromSprint(f.master, sp.ID, c.ID)
	wantConflict(t, err)
	_, err = f.svc.RemoveFromSprint(f.dev, sp.ID, b.ID)
	wantForbidden(t, err)
}
