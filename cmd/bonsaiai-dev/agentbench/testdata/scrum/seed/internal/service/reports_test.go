package service

import (
	"testing"
	"time"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/report"
)

// runSprint plans the items into a new sprint, starts it, finishes those of done and closes
// it, a fortnight after the clock's time; the clock moves on two weeks.
func (f *fixture) runSprint(name string, items []model.Item, done []model.Item) model.Sprint {
	f.t.Helper()
	sp := f.sprint(name, 40)
	f.plan(sp, items...)
	must[model.Sprint](f.t)(f.svc.StartSprint(f.master, sp.ID))
	for _, it := range done {
		f.status(it, model.StatusInProgress, model.StatusDone)
	}
	must[model.Sprint](f.t)(f.svc.CloseSprint(f.master, sp.ID))
	f.clock.Advance(14 * 24 * time.Hour)
	return sp
}

func TestVelocity(t *testing.T) {
	f := newFixture(t)
	var sprints []model.Sprint
	for i, points := range [][]int{{21}, {8, 5}, {13}, {3, 5, 2}} {
		var items []model.Item
		for _, p := range points {
			items = append(items, f.ready("story", p))
		}
		sprints = append(sprints, f.runSprint("Sprint "+string(rune('1'+i)), items, items))
	}
	v := must[report.Velocity](t)(f.svc.Velocity(f.viewer, f.product.ID, 0))
	if v.Mean != 12 || v.Window != 3 || len(v.Sprints) != 3 {
		t.Fatalf("Velocity = %+v, want a mean of 12 over 3 sprints", v)
	}
	if v.Sprints[0].SprintID != sprints[3].ID {
		t.Fatalf("the latest sprint is %d, want %d", v.Sprints[0].SprintID, sprints[3].ID)
	}
	v = must[report.Velocity](t)(f.svc.Velocity(f.viewer, f.product.ID, 4))
	if v.Mean != 14.25 {
		t.Fatalf("Velocity over 4 = %v, want 14.25", v.Mean)
	}
	for _, n := range []int{-1, MaxVelocityWindow + 1} {
		_, err := f.svc.Velocity(f.viewer, f.product.ID, n)
		wantInvalid(t, err, "sprints")
	}
}

func TestBurndown(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 20)
	a, b, c := f.ready("A", 5), f.ready("B", 3), f.ready("C", 8)
	f.plan(sp, a, b, c)
	must[model.Sprint](t)(f.svc.StartSprint(f.master, sp.ID))
	f.status(a, model.StatusInProgress)
	f.status(b, model.StatusInProgress)

	day := 24 * time.Hour
	f.clock.Advance(day)
	f.status(a, model.StatusDone)
	f.clock.Advance(2 * day)
	f.status(b, model.StatusDone)
	f.clock.Advance(day)

	bd := must[report.Burndown](t)(f.svc.Burndown(f.viewer, sp.ID))
	if bd.Total != 16 || len(bd.Days) != 10 {
		t.Fatalf("Burndown: total %d over %d days", bd.Total, len(bd.Days))
	}
	want := []int{16, 11, 11, 8, 8}
	for i, w := range want {
		if r := bd.Days[i].Remaining; r == nil || *r != w {
			t.Fatalf("day %d: remaining %v, want %d", i, r, w)
		}
	}
	if bd.Days[5].Remaining != nil {
		t.Fatalf("tomorrow already has %d points remaining", *bd.Days[5].Remaining)
	}
}

func TestSummary(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 20)
	a, b := f.ready("A", 5), f.ready("B", 3)
	f.plan(sp, a, b)
	must[model.Sprint](t)(f.svc.StartSprint(f.master, sp.ID))
	f.status(a, model.StatusInProgress, model.StatusDone)
	must[model.Task](t)(f.svc.CreateTask(f.dev, b.ID, TaskInput{Title: "Page", Remaining: 5}))

	s := must[report.Summary](t)(f.svc.Summary(f.viewer, sp.ID))
	if s.Committed != 8 || s.Completed != 5 || s.ItemsDone != 1 || s.ItemsTotal != 2 || s.HoursLeft != 5 {
		t.Fatalf("Summary = %+v", s)
	}
	if s.State != model.SprintActive || s.Capacity != 20 || s.Percent != 62 {
		t.Fatalf("Summary = %+v", s)
	}
}
