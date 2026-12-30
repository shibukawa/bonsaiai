package report

import (
	"testing"

	"example.com/scrum/internal/model"
)

func TestSummarize(t *testing.T) {
	sp := sprint(1, 0, model.SprintActive)
	sp.Goal = "Checkout works"
	items := []model.Item{
		item(3, 1, 8, model.StatusInProgress),
		item(1, 1, 5, model.StatusDone),
		item(2, 1, 3, model.StatusReady),
		item(4, 2, 13, model.StatusDone),
	}
	tasks := map[int64][]model.Task{
		3: {{ID: 1, ItemID: 3, Title: "a", Remaining: 4}, {ID: 2, ItemID: 3, Title: "b", Done: true}},
		2: {{ID: 3, ItemID: 2, Title: "c", Remaining: 6}},
	}
	s := Summarize(sp, items, tasks)
	if s.Committed != 16 || s.Completed != 5 || s.ItemsTotal != 3 || s.ItemsDone != 1 {
		t.Fatalf("Summarize = committed %d, completed %d, items %d/%d; want 16, 5, 1/3",
			s.Committed, s.Completed, s.ItemsDone, s.ItemsTotal)
	}
	if s.Percent != 31 || s.HoursLeft != 10 || s.Goal != sp.Goal {
		t.Fatalf("percent %d, hours left %d, goal %q", s.Percent, s.HoursLeft, s.Goal)
	}
	for i, wantID := range []int64{1, 2, 3} {
		if s.Items[i].ID != wantID {
			t.Fatalf("items in order %+v, want by rank", s.Items)
		}
	}
	if s.Items[2].TasksOpen != 1 || s.Items[2].HoursLeft != 4 {
		t.Fatalf("item 3: %+v", s.Items[2])
	}
}

func TestSummarizeEmpty(t *testing.T) {
	s := Summarize(sprint(1, 0, model.SprintPlanned), nil, nil)
	if s.Percent != 0 || s.Items == nil || len(s.Items) != 0 {
		t.Fatalf("empty sprint: %+v", s)
	}
}
