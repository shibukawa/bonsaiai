package api

import (
	"fmt"
	"net/http"
	"testing"
	"time"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/report"
)

func TestBurndownAfterReopening(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	sp := ts.sprint(shop.ID, "S1", 20)
	a := ts.readyItem(shop.ID, "A", 8)
	b := ts.readyItem(shop.ID, "B", 5)
	ts.plan(sp.ID, a.ID)
	ts.plan(sp.ID, b.ID)
	ts.sprintAction(sp.ID, "start")

	day := 24 * time.Hour
	ts.setStatus(a.ID, model.StatusInProgress) // day 1
	ts.setStatus(a.ID, model.StatusDone)
	ts.clock.Advance(day)
	ts.setStatus(a.ID, model.StatusInProgress) // day 2: reopened
	ts.clock.Advance(day)
	ts.setStatus(b.ID, model.StatusInProgress) // day 3
	ts.setStatus(b.ID, model.StatusDone)
	ts.clock.Advance(day)
	ts.setStatus(a.ID, model.StatusDone) // day 4: done again
	ts.clock.Advance(day)
	ts.setStatus(a.ID, model.StatusInProgress) // day 5: reopened once more

	rec := ts.as(viewer, "GET", fmt.Sprintf("/api/sprints/%d/burndown", sp.ID), nil)
	wantStatus(t, rec, http.StatusOK)
	bd := decodeAs[report.Burndown](t, rec)
	for i, want := range []int{5, 13, 8, 0, 8} {
		t.Run(fmt.Sprintf("day %d", i+1), func(t *testing.T) {
			if r := bd.Days[i].Remaining; r == nil || *r != want {
				t.Fatalf("remaining %v, want %d", r, want)
			}
		})
	}
}
