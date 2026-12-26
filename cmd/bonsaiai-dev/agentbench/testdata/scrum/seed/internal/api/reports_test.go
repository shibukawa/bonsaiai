package api

import (
	"fmt"
	"net/http"
	"testing"
	"time"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/report"
)

func TestBurndownAndSummary(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	sp := ts.sprint(shop.ID, "S1", 20)
	a := ts.readyItem(shop.ID, "A", 8)
	b := ts.readyItem(shop.ID, "B", 5)
	ts.plan(sp.ID, a.ID)
	ts.plan(sp.ID, b.ID)
	ts.sprintAction(sp.ID, "start")
	ts.setStatus(a.ID, model.StatusInProgress)
	ts.clock.Advance(24 * time.Hour)
	ts.setStatus(a.ID, model.StatusDone)
	ts.clock.Advance(24 * time.Hour)

	rec := ts.as(viewer, "GET", fmt.Sprintf("/api/sprints/%d/burndown", sp.ID), nil)
	wantStatus(t, rec, http.StatusOK)
	bd := decodeAs[report.Burndown](t, rec)
	if bd.Total != 13 || len(bd.Days) != 10 {
		t.Fatalf("burndown: total %d, %d days", bd.Total, len(bd.Days))
	}
	for i, want := range []int{13, 5, 5} {
		if r := bd.Days[i].Remaining; r == nil || *r != want {
			t.Fatalf("day %d: remaining %v, want %d", i, r, want)
		}
	}
	if bd.Days[3].Remaining != nil {
		t.Fatal("a day still to come has remaining points")
	}

	rec = ts.as(viewer, "GET", fmt.Sprintf("/api/sprints/%d/summary", sp.ID), nil)
	wantStatus(t, rec, http.StatusOK)
	sum := decodeAs[report.Summary](t, rec)
	if sum.Committed != 13 || sum.Completed != 8 || sum.ItemsDone != 1 || sum.ItemsTotal != 2 || sum.Percent != 61 {
		t.Fatalf("summary = %+v", sum)
	}
	wantError(t, ts.as(viewer, "GET", "/api/sprints/999/summary", nil), http.StatusNotFound, codeNotFound)
	wantError(t, ts.as(viewer, "GET", "/api/sprints/999/burndown", nil), http.StatusNotFound, codeNotFound)
}

func TestVelocity(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	for i, points := range []int{13, 5, 8} {
		sp := ts.sprint(shop.ID, fmt.Sprintf("Sprint %d", i+1), 20)
		it := ts.readyItem(shop.ID, "story", points)
		ts.plan(sp.ID, it.ID)
		ts.sprintAction(sp.ID, "start")
		ts.setStatus(it.ID, model.StatusInProgress)
		ts.setStatus(it.ID, model.StatusDone)
		ts.sprintAction(sp.ID, "close")
		ts.clock.Advance(14 * 24 * time.Hour)
	}

	tests := []struct {
		query   string
		mean    float64
		sprints int
	}{
		{"", 8.67, 3},
		{"?sprints=3", 8.67, 3},
		{"?sprints=2", 6.5, 2},
		{"?sprints=1", 8, 1},
	}
	for _, tt := range tests {
		rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/velocity%s", shop.ID, tt.query), nil)
		wantStatus(t, rec, http.StatusOK)
		v := decodeAs[report.Velocity](t, rec)
		if v.Mean != tt.mean || len(v.Sprints) != tt.sprints {
			t.Errorf("%q: velocity %v over %d sprints, want %v over %d", tt.query, v.Mean, len(v.Sprints), tt.mean, tt.sprints)
		}
	}
	for _, q := range []string{"?sprints=x", "?sprints=-2", "?sprints=100"} {
		wantError(t, ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/velocity%s", shop.ID, q), nil),
			http.StatusUnprocessableEntity, codeInvalid)
	}
	wantError(t, ts.as(viewer, "GET", "/api/products/999/velocity", nil), http.StatusNotFound, codeNotFound)
}
