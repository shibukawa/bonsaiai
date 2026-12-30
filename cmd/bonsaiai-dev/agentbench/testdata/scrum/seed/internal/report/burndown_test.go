package report

import (
	"testing"

	"example.com/scrum/internal/model"
)

func TestComputeBurndown(t *testing.T) {
	sp := sprint(1, 0, model.SprintActive) // ten days from day1
	items := []model.Item{
		item(1, 1, 5, model.StatusDone),
		item(2, 1, 3, model.StatusDone),
		item(3, 1, 8, model.StatusInProgress),
		item(4, 1, 2, model.StatusReady),
		item(5, 2, 13, model.StatusDone),    // another sprint
		item(6, 1, 21, model.StatusRemoved), // removed
	}
	history := map[int64][]model.Change{
		1: changes(1, model.StatusReady, -3, model.StatusInProgress, 0, model.StatusDone, 1),
		2: changes(2, model.StatusReady, -3, model.StatusInProgress, 1, model.StatusDone, 3),
		3: changes(3, model.StatusReady, -3, model.StatusInProgress, 2),
		4: changes(4, model.StatusReady, -1),
		5: changes(5, model.StatusReady, -1, model.StatusInProgress, 0, model.StatusDone, 0),
	}
	today := day1.AddDays(4)
	b := ComputeBurndown(sp, items, history, today)

	if b.Total != 18 {
		t.Fatalf("Total = %d, want 18", b.Total)
	}
	if len(b.Days) != 10 {
		t.Fatalf("%d days, want 10", len(b.Days))
	}
	want := []int{18, 13, 13, 10, 10}
	for i, w := range want {
		d := b.Days[i]
		if d.Remaining == nil || *d.Remaining != w {
			t.Errorf("day %d (%v): remaining = %v, want %d", i, d.Date, d.Remaining, w)
		}
	}
	for _, d := range b.Days[len(want):] {
		if d.Remaining != nil {
			t.Errorf("%v is still to come but has remaining %d", d.Date, *d.Remaining)
		}
	}
	if b.Days[0].Ideal != 18 || b.Days[9].Ideal != 0 || b.Days[3].Ideal != 12 {
		t.Errorf("ideal line = %v, %v, %v; want 18, 12, 0", b.Days[0].Ideal, b.Days[3].Ideal, b.Days[9].Ideal)
	}
}

func TestComputeBurndownDayBoundary(t *testing.T) {
	sp := sprint(1, 0, model.SprintActive)
	items := []model.Item{item(1, 1, 5, model.StatusDone)}
	last := day1.End().Add(-1) // the last instant of the first day
	history := map[int64][]model.Change{1: {
		{ItemID: 1, From: model.StatusReady, To: model.StatusInProgress, At: day1.Start()},
		{ItemID: 1, From: model.StatusInProgress, To: model.StatusDone, At: last},
	}}
	b := ComputeBurndown(sp, items, history, day1.AddDays(1))
	if got := *b.Days[0].Remaining; got != 0 {
		t.Fatalf("an item done at %v still counts on its day: remaining %d", last, got)
	}
}

func TestDoneBy(t *testing.T) {
	h := changes(1, model.StatusReady, 0, model.StatusInProgress, 1, model.StatusDone, 2)
	tests := []struct {
		day  int
		want bool
	}{{0, false}, {1, false}, {2, true}, {5, true}}
	for _, tt := range tests {
		if got := DoneBy(h, day1.AddDays(tt.day).End()); got != tt.want {
			t.Errorf("DoneBy(end of day %d) = %v, want %v", tt.day, got, tt.want)
		}
	}
	if DoneBy(nil, at(3)) {
		t.Error("an item without history is done")
	}
}

func TestIdealOneDay(t *testing.T) {
	if got := ideal(8, 0, 1); got != 0 {
		t.Fatalf("ideal of a one-day sprint = %v, want 0", got)
	}
}
