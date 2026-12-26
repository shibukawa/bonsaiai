package api

import (
	"fmt"
	"net/http"
	"testing"
	"time"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/report"
)

func TestVelocityOfANewTeam(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	velocity := func(query string) report.Velocity {
		rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/velocity%s", shop.ID, query), nil)
		wantStatus(t, rec, http.StatusOK)
		return decodeAs[report.Velocity](t, rec)
	}
	if v := velocity(""); v.Mean != 0 || len(v.Sprints) != 0 {
		t.Fatalf("no sprint closed: velocity %v over %d sprints", v.Mean, len(v.Sprints))
	}
	runSprint := func(name string, points int) {
		sp := ts.sprint(shop.ID, name, 20)
		it := ts.readyItem(shop.ID, "story", points)
		ts.plan(sp.ID, it.ID)
		ts.sprintAction(sp.ID, "start")
		ts.setStatus(it.ID, model.StatusInProgress)
		ts.setStatus(it.ID, model.StatusDone)
		ts.sprintAction(sp.ID, "close")
		ts.clock.Advance(14 * 24 * time.Hour)
	}
	runSprint("Sprint 1", 8)
	runSprint("Sprint 2", 5)
	// An active sprint does not count.
	active := ts.sprint(shop.ID, "Sprint 3", 20)
	it := ts.readyItem(shop.ID, "story", 13)
	ts.plan(active.ID, it.ID)
	ts.sprintAction(active.ID, "start")

	tests := []struct {
		query   string
		mean    float64
		sprints int
	}{
		{"", 6.5, 2},
		{"?sprints=2", 6.5, 2},
		{"?sprints=3", 6.5, 2},
		{"?sprints=5", 6.5, 2},
		{"?sprints=1", 5, 1},
	}
	for _, tt := range tests {
		t.Run("window"+tt.query, func(t *testing.T) {
			v := velocity(tt.query)
			if v.Mean != tt.mean || len(v.Sprints) != tt.sprints {
				t.Fatalf("velocity %v over %d sprints, want %v over %d", v.Mean, len(v.Sprints), tt.mean, tt.sprints)
			}
		})
	}
}
