package api

import (
	"fmt"
	"net/http"
	"slices"
	"testing"

	"example.com/scrum/internal/model"
)

// carriedOver returns the carried_over of a sprint's summary, failing if it is missing.
func carriedOver(t *testing.T, ts *testServer, sprintID int64) []int64 {
	t.Helper()
	rec := ts.as(viewer, "GET", fmt.Sprintf("/api/sprints/%d/summary", sprintID), nil)
	wantStatus(t, rec, http.StatusOK)
	sum := decodeAs[struct {
		Committed   int      `json:"committed"`
		CarriedOver *[]int64 `json:"carried_over"`
	}](t, rec)
	if sum.CarriedOver == nil {
		t.Fatalf("no carried_over in %s", rec.Body)
	}
	return *sum.CarriedOver
}

func TestSprintSummaryCarriedOver(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	a := ts.readyItem(shop.ID, "A", 3)
	b := ts.readyItem(shop.ID, "B", 5)
	c := ts.readyItem(shop.ID, "C", 2)
	d := ts.readyItem(shop.ID, "D", 1)
	e := ts.readyItem(shop.ID, "E", 8)
	sp := ts.sprint(shop.ID, "S1", 30)
	for _, it := range []model.Item{e, b, d, a} {
		ts.plan(sp.ID, it.ID)
	}

	t.Run("planned", func(t *testing.T) {
		if got := carriedOver(t, ts, sp.ID); len(got) != 0 {
			t.Fatalf("carried_over %v of a planned sprint", got)
		}
	})
	ts.sprintAction(sp.ID, "start")
	ts.setStatus(a.ID, model.StatusInProgress)
	ts.setStatus(a.ID, model.StatusDone)
	ts.setStatus(e.ID, model.StatusInProgress)
	t.Run("active", func(t *testing.T) {
		if got := carriedOver(t, ts, sp.ID); len(got) != 0 {
			t.Fatalf("carried_over %v of an active sprint", got)
		}
	})
	ts.sprintAction(sp.ID, "close")
	want := []int64{b.ID, d.ID, e.ID}
	t.Run("closed", func(t *testing.T) {
		if got := carriedOver(t, ts, sp.ID); !slices.Equal(got, want) {
			t.Fatalf("carried_over %v, want %v", got, want)
		}
		if got := ts.backlog(shop.ID); !slices.Equal(got[:3], want) {
			t.Fatalf("backlog %v does not start with %v", got, want)
		}
	})
	t.Run("kept after later changes", func(t *testing.T) {
		wantStatus(t, ts.as(owner, "POST", fmt.Sprintf("/api/items/%d/move", e.ID), map[string]any{"rank": 1}), http.StatusOK)
		next := ts.sprint(shop.ID, "S2", 30)
		ts.plan(next.ID, d.ID)
		ts.plan(next.ID, c.ID)
		ts.sprintAction(next.ID, "start")
		ts.setStatus(d.ID, model.StatusInProgress)
		ts.setStatus(d.ID, model.StatusDone)
		if got := carriedOver(t, ts, sp.ID); !slices.Equal(got, want) {
			t.Fatalf("carried_over %v after later changes, want %v", got, want)
		}
		ts.sprintAction(next.ID, "close")
		if got := carriedOver(t, ts, next.ID); !slices.Equal(got, []int64{c.ID}) {
			t.Fatalf("second sprint: carried_over %v, want [%d]", got, c.ID)
		}
	})
}

func TestSprintSummaryNothingCarriedOver(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	a := ts.readyItem(shop.ID, "A", 3)
	ts.readyItem(shop.ID, "Not planned", 5)
	sp := ts.sprint(shop.ID, "S1", 30)
	ts.plan(sp.ID, a.ID)
	ts.sprintAction(sp.ID, "start")
	ts.setStatus(a.ID, model.StatusInProgress)
	ts.setStatus(a.ID, model.StatusDone)
	ts.sprintAction(sp.ID, "close")
	if got := carriedOver(t, ts, sp.ID); len(got) != 0 {
		t.Fatalf("carried_over %v, want []", got)
	}
	empty := ts.sprint(shop.ID, "S2", 30)
	ts.sprintAction(empty.ID, "start")
	ts.sprintAction(empty.ID, "close")
	if got := carriedOver(t, ts, empty.ID); len(got) != 0 {
		t.Fatalf("carried_over %v of an empty sprint, want []", got)
	}
}
