package service

import (
	"testing"

	"example.com/scrum/internal/model"
)

func TestWorkflow(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 20)
	story := f.ready("Cart", 5)
	f.plan(sp, story)
	must[model.Sprint](t)(f.svc.StartSprint(f.master, sp.ID))

	steps := []model.Status{model.StatusInProgress, model.StatusDone, model.StatusInProgress, model.StatusDone}
	for _, to := range steps {
		f.clock.Advance(time30m)
		got, err := f.svc.ChangeStatus(f.dev, story.ID, to)
		if err != nil {
			t.Fatalf("to %s: %v", to, err)
		}
		if got.Status != to {
			t.Fatalf("status %s, want %s", got.Status, to)
		}
	}
	history := f.store.Changes(story.ID)
	want := []model.Status{model.StatusReady, model.StatusInProgress, model.StatusDone, model.StatusInProgress, model.StatusDone}
	if len(history) != len(want) {
		t.Fatalf("%d changes recorded, want %d", len(history), len(want))
	}
	from := model.StatusNew
	for i, ch := range history {
		if ch.From != from || ch.To != want[i] || ch.ItemID != story.ID {
			t.Fatalf("change %d = %+v, want %s to %s", i, ch, from, want[i])
		}
		from = ch.To
	}
	if !history[4].At.Equal(start.Add(4 * time30m)) {
		t.Fatalf("the last change is at %v", history[4].At)
	}
}

func TestStatusRules(t *testing.T) {
	f := newFixture(t)
	planned := f.sprint("Planned", 20)
	unestimated := f.item("Unestimated story", 0)
	bug := must[model.Item](t)(f.svc.CreateItem(f.owner, f.product.ID, ItemInput{Title: "Bug", Kind: model.KindBug}))
	loose := f.ready("In no sprint", 3)
	waiting := f.ready("In a planned sprint", 3)
	f.plan(planned, waiting)

	tests := []struct {
		name string
		id   int64
		to   model.Status
		ok   bool
	}{
		{"story without points to ready", unestimated.ID, model.StatusReady, false},
		{"bug without points to ready", bug.ID, model.StatusReady, true},
		{"new to in progress", unestimated.ID, model.StatusInProgress, false},
		{"new to done", unestimated.ID, model.StatusDone, false},
		{"ready again", loose.ID, model.StatusReady, false},
		{"ready back to new", loose.ID, model.StatusNew, false},
		{"started outside a sprint", loose.ID, model.StatusInProgress, false},
		{"started in a planned sprint", waiting.ID, model.StatusInProgress, false},
		{"ready to done", waiting.ID, model.StatusDone, false},
	}
	for _, tt := range tests {
		_, err := f.svc.ChangeStatus(f.dev, tt.id, tt.to)
		if tt.ok && err != nil {
			t.Errorf("%s: %v", tt.name, err)
		}
		if !tt.ok && !IsConflict(err) {
			t.Errorf("%s: err = %v, want a conflict", tt.name, err)
		}
	}
	_, err := f.svc.ChangeStatus(f.dev, loose.ID, "doing")
	wantInvalid(t, err, "status")
}

func TestRemoval(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 20)
	a := f.ready("A", 3)
	b := f.ready("B", 5)
	c := f.item("C", 0)
	f.plan(sp, b)

	for _, u := range []model.User{f.master, f.dev, f.viewer} {
		_, err := f.svc.ChangeStatus(u, b.ID, model.StatusRemoved)
		wantForbidden(t, err)
	}
	got := must[model.Item](t)(f.svc.ChangeStatus(f.owner, b.ID, model.StatusRemoved))
	if got.Rank != 0 || got.SprintID != 0 {
		t.Fatalf("a removed item keeps rank %d and sprint %d", got.Rank, got.SprintID)
	}
	if order := f.order(); len(order) != 2 || order[0] != a.ID || order[1] != c.ID {
		t.Fatalf("order %v, want [%d %d]", order, a.ID, c.ID)
	}
	if h := f.store.Changes(b.ID); h[len(h)-1].To != model.StatusRemoved {
		t.Fatalf("removal not recorded: %+v", h)
	}
	for _, to := range []model.Status{model.StatusNew, model.StatusReady, model.StatusRemoved} {
		_, err := f.svc.ChangeStatus(f.owner, b.ID, to)
		wantConflict(t, err)
	}
	_, err := f.svc.ChangeStatus(f.viewer, a.ID, model.StatusInProgress)
	wantForbidden(t, err)
}
