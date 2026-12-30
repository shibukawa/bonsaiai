package report

import (
	"testing"

	"example.com/scrum/internal/model"
)

func TestComputeVelocity(t *testing.T) {
	sprints := []model.Sprint{
		sprint(1, 0, model.SprintClosed),
		sprint(2, 1, model.SprintClosed),
		sprint(3, 2, model.SprintClosed),
		sprint(4, 3, model.SprintClosed),
		sprint(5, 4, model.SprintPlanned),
	}
	items := []model.Item{
		item(1, 1, 21, model.StatusDone), // sprint 1: 21, outside a window of 3
		item(2, 2, 8, model.StatusDone),  // sprint 2: 8 + 5
		item(3, 2, 5, model.StatusDone),
		item(4, 3, 13, model.StatusDone), // sprint 3: 13
		item(5, 3, 3, model.StatusRemoved),
		item(6, 4, 2, model.StatusDone), // sprint 4: 2 + 8
		item(7, 4, 8, model.StatusDone),
		item(8, 5, 5, model.StatusReady), // planned sprint
		item(9, 0, 3, model.StatusDone),  // in no sprint
	}
	tests := []struct {
		n          int
		wantMean   float64
		wantPoints []int
	}{
		{3, 12, []int{10, 13, 13}},
		{0, 12, []int{10, 13, 13}}, // the default window
		{2, 11.5, []int{10, 13}},
		{4, 14.25, []int{10, 13, 13, 21}},
	}
	for _, tt := range tests {
		v := ComputeVelocity(sprints, items, tt.n)
		if v.Mean != tt.wantMean {
			t.Errorf("n=%d: Mean = %v, want %v", tt.n, v.Mean, tt.wantMean)
		}
		if len(v.Sprints) != len(tt.wantPoints) {
			t.Errorf("n=%d: %d sprints, want %d", tt.n, len(v.Sprints), len(tt.wantPoints))
			continue
		}
		for i, sp := range v.Sprints {
			if sp.Points != tt.wantPoints[i] {
				t.Errorf("n=%d: sprint %d has %d points, want %d", tt.n, sp.SprintID, sp.Points, tt.wantPoints[i])
			}
		}
	}
}

func TestComputeVelocityOrdersByEnd(t *testing.T) {
	// Sprint 3 was created first but ended last.
	sprints := []model.Sprint{
		sprint(3, 5, model.SprintClosed),
		sprint(1, 1, model.SprintClosed),
		sprint(2, 2, model.SprintClosed),
		sprint(4, 0, model.SprintClosed),
	}
	items := []model.Item{
		item(1, 3, 1, model.StatusDone),
		item(2, 1, 2, model.StatusDone),
		item(3, 2, 3, model.StatusDone),
		item(4, 4, 21, model.StatusDone),
	}
	v := ComputeVelocity(sprints, items, 3)
	if got := [3]int64{v.Sprints[0].SprintID, v.Sprints[1].SprintID, v.Sprints[2].SprintID}; got != [3]int64{3, 2, 1} {
		t.Fatalf("sprints in order %v, want [3 2 1]", got)
	}
	if v.Mean != 2 {
		t.Fatalf("Mean = %v, want 2", v.Mean)
	}
}
