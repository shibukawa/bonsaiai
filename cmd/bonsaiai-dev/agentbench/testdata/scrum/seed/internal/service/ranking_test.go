package service

import (
	"slices"
	"testing"

	"example.com/scrum/internal/model"
)

func TestMoveItemUp(t *testing.T) {
	f := newFixture(t)
	a, b, c, d, e := f.item("A", 0), f.item("B", 0), f.item("C", 0), f.item("D", 0), f.item("E", 0)
	tests := []struct {
		id   int64
		rank int
		want []int64
	}{
		{d.ID, 1, []int64{d.ID, a.ID, b.ID, c.ID, e.ID}},
		{c.ID, 2, []int64{d.ID, c.ID, a.ID, b.ID, e.ID}},
		{e.ID, 4, []int64{d.ID, c.ID, a.ID, e.ID, b.ID}},
		{a.ID, 3, []int64{d.ID, c.ID, a.ID, e.ID, b.ID}}, // already there
	}
	for _, tt := range tests {
		f.clock.Advance(time30m)
		got := must[model.Item](t)(f.svc.MoveItem(f.owner, tt.id, tt.rank))
		if got.Rank != tt.rank {
			t.Fatalf("MoveItem(%d, %d) returned rank %d", tt.id, tt.rank, got.Rank)
		}
		if order := f.order(); !slices.Equal(order, tt.want) {
			t.Fatalf("after MoveItem(%d, %d): order %v, want %v", tt.id, tt.rank, order, tt.want)
		}
	}
	if moved := f.get(d.ID); !moved.UpdatedAt.Equal(start.Add(time30m)) {
		t.Errorf("the moved item's UpdatedAt = %v", moved.UpdatedAt)
	}
	if passed := f.get(a.ID); !passed.UpdatedAt.Equal(start) {
		t.Errorf("an item that was moved aside has UpdatedAt %v, want %v", passed.UpdatedAt, start)
	}
}

func TestMoveItemErrors(t *testing.T) {
	f := newFixture(t)
	a, b, _ := f.item("A", 0), f.item("B", 0), f.item("C", 0)
	for _, rank := range []int{0, -1, 4} {
		_, err := f.svc.MoveItem(f.owner, b.ID, rank)
		wantInvalid(t, err, "rank")
	}
	_, err := f.svc.MoveItem(f.master, b.ID, 1)
	wantForbidden(t, err)
	must[model.Item](t)(f.svc.DeleteItem(f.owner, a.ID))
	_, err = f.svc.MoveItem(f.owner, a.ID, 1)
	wantConflict(t, err)
}

func TestRanksArePerProduct(t *testing.T) {
	f := newFixture(t)
	f.item("A", 0)
	other := must[model.Product](t)(f.svc.CreateProduct(f.owner, ProductInput{Name: "Blog"}))
	it := must[model.Item](t)(f.svc.CreateItem(f.owner, other.ID, ItemInput{Title: "Posts"}))
	if it.Rank != 1 {
		t.Fatalf("the first item of a second product has rank %d", it.Rank)
	}
}

func TestLiftToTop(t *testing.T) {
	items := []model.Item{{ID: 1, Rank: 1}, {ID: 2, Rank: 2}, {ID: 3, Rank: 3}}
	got := liftToTop(items, func(it model.Item) bool { return it.ID == 3 })
	var ids []int64
	for i, it := range got {
		if it.Rank != i+1 {
			t.Fatalf("rank %d at place %d", it.Rank, i+1)
		}
		ids = append(ids, it.ID)
	}
	if !slices.Equal(ids, []int64{3, 1, 2}) {
		t.Fatalf("order %v, want [3 1 2]", ids)
	}
}
