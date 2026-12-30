package service

import (
	"slices"
	"testing"

	"example.com/scrum/internal/model"
)

func TestCreateItem(t *testing.T) {
	f := newFixture(t)
	a := f.item("Cart", 0)
	b := must[model.Item](t)(f.svc.CreateItem(f.owner, f.product.ID, ItemInput{
		Title: "  Crash on empty cart ", Kind: model.KindBug, Points: 3,
		Labels: []string{"UI", "cart", "ui"}, AssigneeID: f.dev.ID,
	}))
	if a.Rank != 1 || b.Rank != 2 {
		t.Fatalf("ranks %d, %d; want 1, 2", a.Rank, b.Rank)
	}
	if a.Kind != model.KindStory || a.Status != model.StatusNew {
		t.Fatalf("a new item is a %s in %s", a.Kind, a.Status)
	}
	if b.Title != "Crash on empty cart" || !slices.Equal(b.Labels, []string{"cart", "ui"}) {
		t.Fatalf("CreateItem = %+v", b)
	}
	if !b.CreatedAt.Equal(start) || !b.UpdatedAt.Equal(start) {
		t.Fatalf("times %v, %v; want %v", b.CreatedAt, b.UpdatedAt, start)
	}
}

func TestCreateItemInvalid(t *testing.T) {
	f := newFixture(t)
	tests := []struct {
		in    ItemInput
		field string
	}{
		{ItemInput{Title: ""}, "title"},
		{ItemInput{Title: "x", Points: 4}, "points"},
		{ItemInput{Title: "x", Kind: "epic"}, "kind"},
		{ItemInput{Title: "x", Labels: []string{"a b"}}, "labels"},
		{ItemInput{Title: "x", AssigneeID: 99}, "assignee_id"},
		{ItemInput{Title: "x", AssigneeID: f.viewer.ID}, "assignee_id"},
	}
	for _, tt := range tests {
		_, err := f.svc.CreateItem(f.owner, f.product.ID, tt.in)
		wantInvalid(t, err, tt.field)
	}
	_, err := f.svc.CreateItem(f.dev, f.product.ID, ItemInput{Title: "x"})
	wantForbidden(t, err)
	if n := len(f.order()); n != 0 {
		t.Fatalf("%d items were created", n)
	}
}

func TestUpdateItem(t *testing.T) {
	f := newFixture(t)
	it := f.item("Cart", 0)
	f.clock.Advance(time30m)
	title, points, labels := "Shopping cart", 5, []string{"Cart"}
	got := must[model.Item](t)(f.svc.UpdateItem(f.owner, it.ID, ItemPatch{Title: &title, Points: &points, Labels: &labels}))
	if got.Title != title || got.Points != 5 || !slices.Equal(got.Labels, []string{"cart"}) {
		t.Fatalf("UpdateItem = %+v", got)
	}
	if !got.UpdatedAt.Equal(start.Add(time30m)) || !got.CreatedAt.Equal(start) {
		t.Fatalf("UpdatedAt %v, CreatedAt %v", got.UpdatedAt, got.CreatedAt)
	}
	if stored := f.get(it.ID); stored.Title != title {
		t.Fatalf("the change was not stored: %+v", stored)
	}

	f.status(got, model.StatusReady)
	zero := 0
	_, err := f.svc.UpdateItem(f.owner, it.ID, ItemPatch{Points: &zero})
	wantConflict(t, err)
	_, err = f.svc.UpdateItem(f.dev, it.ID, ItemPatch{Title: &title})
	wantForbidden(t, err)
}

func TestUpdateItemInSprintKeepsCapacity(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 10)
	a := f.ready("A", 5)
	b := f.ready("B", 3)
	f.plan(sp, a, b)
	eight := 8
	_, err := f.svc.UpdateItem(f.owner, b.ID, ItemPatch{Points: &eight})
	wantConflict(t, err)
	five := 5
	if got := must[model.Item](t)(f.svc.UpdateItem(f.owner, b.ID, ItemPatch{Points: &five})); got.Points != 5 {
		t.Fatalf("points = %d, want 5", got.Points)
	}
}

func TestDeleteItemRemoves(t *testing.T) {
	f := newFixture(t)
	a, b, c := f.item("A", 0), f.item("B", 0), f.item("C", 0)
	got := must[model.Item](t)(f.svc.DeleteItem(f.owner, b.ID))
	if got.Status != model.StatusRemoved || got.Rank != 0 {
		t.Fatalf("DeleteItem = %+v", got)
	}
	if order := f.order(); !slices.Equal(order, []int64{a.ID, c.ID}) {
		t.Fatalf("order %v, want [%d %d]", order, a.ID, c.ID)
	}
	title := "B2"
	_, err := f.svc.UpdateItem(f.owner, b.ID, ItemPatch{Title: &title})
	wantConflict(t, err)
	_, err = f.svc.DeleteItem(f.owner, b.ID)
	wantConflict(t, err)
	if d := f.item("D", 0); d.Rank != 3 {
		t.Fatalf("a new item after a removal has rank %d, want 3", d.Rank)
	}
}
