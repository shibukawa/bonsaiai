package service

import (
	"slices"
	"testing"
	"time"

	"example.com/scrum/internal/model"
)

func TestCreateSprint(t *testing.T) {
	f := newFixture(t)
	day := model.DateOf(start)
	sp := must[model.Sprint](t)(f.svc.CreateSprint(f.master, f.product.ID, SprintInput{
		Name: " Sprint 1 ", Goal: "Checkout", Start: day, End: day.AddDays(13), Capacity: 30,
	}))
	if sp.Name != "Sprint 1" || sp.State != model.SprintPlanned || sp.ProductID != f.product.ID {
		t.Fatalf("CreateSprint = %+v", sp)
	}
	_, err := f.svc.CreateSprint(f.master, f.product.ID, SprintInput{Name: "x", Start: day, End: day.AddDays(-1), Capacity: 1})
	wantInvalid(t, err, "end")
	_, err = f.svc.CreateSprint(f.master, f.product.ID, SprintInput{Name: "x", Start: day, End: day, Capacity: 0})
	wantInvalid(t, err, "capacity")
	_, err = f.svc.CreateSprint(f.dev, f.product.ID, SprintInput{Name: "x", Start: day, End: day, Capacity: 1})
	wantForbidden(t, err)
}

func TestSprintsByStart(t *testing.T) {
	f := newFixture(t)
	f.clock.Advance(14 * 24 * time.Hour)
	later := f.sprint("Later", 10)
	f.clock.Set(start)
	earlier := f.sprint("Earlier", 10)
	list := must[[]model.Sprint](t)(f.svc.Sprints(f.viewer, f.product.ID))
	if len(list) != 2 || list[0].ID != earlier.ID || list[1].ID != later.ID {
		t.Fatalf("Sprints = %+v", list)
	}
}

func TestUpdateSprint(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 10)
	f.plan(sp, f.ready("A", 8))
	goal, capacity := "Ship it", 12
	got := must[model.Sprint](t)(f.svc.UpdateSprint(f.master, sp.ID, SprintPatch{Goal: &goal, Capacity: &capacity}))
	if got.Goal != goal || got.Capacity != 12 || got.Name != "S1" {
		t.Fatalf("UpdateSprint = %+v", got)
	}
	small := 5
	_, err := f.svc.UpdateSprint(f.master, sp.ID, SprintPatch{Capacity: &small})
	wantConflict(t, err)
}

func TestOneActiveSprint(t *testing.T) {
	f := newFixture(t)
	a := f.sprint("A", 10)
	b := f.sprint("B", 10)
	got := must[model.Sprint](t)(f.svc.StartSprint(f.master, a.ID))
	if got.State != model.SprintActive {
		t.Fatalf("state %s after start", got.State)
	}
	_, err := f.svc.StartSprint(f.master, b.ID)
	wantConflict(t, err)
	_, err = f.svc.StartSprint(f.master, a.ID)
	wantConflict(t, err)
	_, err = f.svc.CloseSprint(f.master, b.ID)
	wantConflict(t, err)

	must[model.Sprint](t)(f.svc.CloseSprint(f.master, a.ID))
	must[model.Sprint](t)(f.svc.StartSprint(f.master, b.ID))
	_, err = f.svc.StartSprint(f.master, a.ID)
	wantConflict(t, err)
	name := "A2"
	_, err = f.svc.UpdateSprint(f.master, a.ID, SprintPatch{Name: &name})
	wantConflict(t, err)
}

func TestCloseSprint(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 20)
	top := f.ready("Top, not planned", 1)
	done := f.ready("Done", 5)
	middle := f.item("Middle, not planned", 0)
	started := f.ready("Started", 3)
	bottom := f.item("Bottom, not planned", 0)
	f.plan(sp, done, started)
	must[model.Sprint](t)(f.svc.StartSprint(f.master, sp.ID))
	f.status(done, model.StatusInProgress, model.StatusDone)
	f.status(started, model.StatusInProgress)

	f.clock.Advance(time30m)
	closed := must[model.Sprint](t)(f.svc.CloseSprint(f.master, sp.ID))
	if closed.State != model.SprintClosed {
		t.Fatalf("state %s after close", closed.State)
	}
	back := f.get(started.ID)
	if back.SprintID != 0 || back.Status != model.StatusReady || back.Rank != 1 {
		t.Fatalf("the unfinished item after close: %+v", back)
	}
	if kept := f.get(done.ID); kept.SprintID != sp.ID || kept.Status != model.StatusDone {
		t.Fatalf("the done item after close: %+v", kept)
	}
	want := []int64{started.ID, top.ID, done.ID, middle.ID, bottom.ID}
	if order := f.order(); !slices.Equal(order, want) {
		t.Fatalf("order %v, want %v", order, want)
	}
	h := f.store.Changes(started.ID)
	if last := h[len(h)-1]; last.From != model.StatusInProgress || last.To != model.StatusReady || !last.At.Equal(start.Add(time30m)) {
		t.Fatalf("the move back to ready: %+v", last)
	}
}

func TestCloseSprintAllDone(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 20)
	a := f.ready("A", 5)
	b := f.item("B", 0)
	f.plan(sp, a)
	must[model.Sprint](t)(f.svc.StartSprint(f.master, sp.ID))
	f.status(a, model.StatusInProgress, model.StatusDone)
	must[model.Sprint](t)(f.svc.CloseSprint(f.master, sp.ID))
	if order := f.order(); !slices.Equal(order, []int64{a.ID, b.ID}) {
		t.Fatalf("order %v, want [%d %d]", order, a.ID, b.ID)
	}
}
