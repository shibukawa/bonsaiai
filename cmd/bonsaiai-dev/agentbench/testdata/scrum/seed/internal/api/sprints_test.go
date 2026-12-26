package api

import (
	"fmt"
	"net/http"
	"slices"
	"testing"

	"example.com/scrum/internal/model"
)

func TestCreateSprint(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	path := fmt.Sprintf("/api/products/%d/sprints", shop.ID)
	rec := ts.as(master, "POST", path, map[string]any{
		"name": "Sprint 1", "goal": "Checkout", "start": "2025-03-03", "end": "2025-03-14", "capacity": 21,
	})
	wantStatus(t, rec, http.StatusCreated)
	sp := decodeAs[model.Sprint](t, rec)
	if sp.State != model.SprintPlanned || sp.Start.String() != "2025-03-03" || sp.End.String() != "2025-03-14" {
		t.Fatalf("created %+v", sp)
	}

	tests := []struct {
		body  map[string]any
		field string
	}{
		{map[string]any{"name": "S", "start": "03/03/2025", "end": "2025-03-14", "capacity": 5}, "start"},
		{map[string]any{"name": "S", "start": "2025-03-03", "capacity": 5}, "end"},
		{map[string]any{"name": "S", "start": "2025-03-03", "end": "2025-03-01", "capacity": 5}, "end"},
		{map[string]any{"name": "S", "start": "2025-03-03", "end": "2025-03-14"}, "capacity"},
		{map[string]any{"start": "2025-03-03", "end": "2025-03-14", "capacity": 5}, "name"},
	}
	for _, tt := range tests {
		e := wantError(t, ts.as(master, "POST", path, tt.body), http.StatusUnprocessableEntity, codeInvalid)
		if e.Field != tt.field {
			t.Errorf("%v: field %q, want %q", tt.body, e.Field, tt.field)
		}
	}
	wantError(t, ts.as(dev, "POST", path, map[string]any{"name": "S"}), http.StatusForbidden, codeForbidden)

	rec = ts.as(viewer, "GET", path, nil)
	wantStatus(t, rec, http.StatusOK)
	if list := decodeAs[sprintsResponse](t, rec).Sprints; len(list) != 1 || list[0].ID != sp.ID {
		t.Fatalf("sprints = %+v", list)
	}
}

func TestPlanSprint(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	sp := ts.sprint(shop.ID, "S1", 8)
	a := ts.readyItem(shop.ID, "A", 5)
	b := ts.readyItem(shop.ID, "B", 3)
	c := ts.readyItem(shop.ID, "C", 1)
	fresh := ts.item(shop.ID, map[string]any{"title": "New", "points": 2})
	ts.plan(sp.ID, b.ID)
	ts.plan(sp.ID, a.ID)

	items := fmt.Sprintf("/api/sprints/%d/items", sp.ID)
	wantError(t, ts.as(master, "POST", items, map[string]any{"item_id": c.ID}), http.StatusConflict, codeConflict)
	wantError(t, ts.as(master, "POST", items, map[string]any{"item_id": fresh.ID}), http.StatusConflict, codeConflict)
	wantError(t, ts.as(master, "POST", items, map[string]any{}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(master, "POST", items, map[string]any{"item_id": 999}), http.StatusNotFound, codeNotFound)
	wantError(t, ts.as(dev, "POST", items, map[string]any{"item_id": c.ID}), http.StatusForbidden, codeForbidden)

	rec := ts.as(viewer, "GET", fmt.Sprintf("/api/sprints/%d", sp.ID), nil)
	wantStatus(t, rec, http.StatusOK)
	view := decodeAs[sprintView](t, rec)
	var ids []int64
	for _, it := range view.Items {
		ids = append(ids, it.ID)
	}
	if view.Name != "S1" || view.Committed != 8 || !slices.Equal(ids, []int64{a.ID, b.ID}) {
		t.Fatalf("sprint = %+v", view)
	}

	wantStatus(t, ts.as(master, "DELETE", fmt.Sprintf("%s/%d", items, b.ID), nil), http.StatusNoContent)
	wantError(t, ts.as(master, "DELETE", fmt.Sprintf("%s/%d", items, b.ID), nil), http.StatusConflict, codeConflict)
	ts.plan(sp.ID, c.ID)
}

func TestUpdateSprint(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	sp := ts.sprint(shop.ID, "S1", 10)
	ts.plan(sp.ID, ts.readyItem(shop.ID, "A", 8).ID)
	path := fmt.Sprintf("/api/sprints/%d", sp.ID)

	rec := ts.as(master, "PATCH", path, map[string]any{"goal": "Pay", "end": "2025-03-07"})
	wantStatus(t, rec, http.StatusOK)
	if got := decodeAs[sprintView](t, rec); got.Goal != "Pay" || got.End.String() != "2025-03-07" || got.Capacity != 10 {
		t.Fatalf("patched %+v", got)
	}
	wantError(t, ts.as(master, "PATCH", path, map[string]any{"capacity": 5}), http.StatusConflict, codeConflict)
	wantError(t, ts.as(master, "PATCH", path, map[string]any{"start": "soon"}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(dev, "PATCH", path, map[string]any{"goal": "x"}), http.StatusForbidden, codeForbidden)
}

func TestSprintLifecycle(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	sp := ts.sprint(shop.ID, "S1", 20)
	next := ts.sprint(shop.ID, "S2", 20)
	top := ts.item(shop.ID, map[string]any{"title": "Top"})
	done := ts.readyItem(shop.ID, "Done", 5)
	left := ts.readyItem(shop.ID, "Left", 3)
	ts.plan(sp.ID, done.ID)
	ts.plan(sp.ID, left.ID)

	if v := ts.sprintAction(sp.ID, "start"); v.State != model.SprintActive {
		t.Fatalf("started: %+v", v.Sprint)
	}
	wantError(t, ts.as(master, "POST", fmt.Sprintf("/api/sprints/%d/start", next.ID), nil), http.StatusConflict, codeConflict)
	wantError(t, ts.as(master, "POST", fmt.Sprintf("/api/sprints/%d/close", next.ID), nil), http.StatusConflict, codeConflict)
	wantError(t, ts.as(dev, "POST", fmt.Sprintf("/api/sprints/%d/close", sp.ID), nil), http.StatusForbidden, codeForbidden)

	ts.setStatus(done.ID, model.StatusInProgress)
	ts.setStatus(done.ID, model.StatusDone)
	ts.setStatus(left.ID, model.StatusInProgress)

	closed := ts.sprintAction(sp.ID, "close")
	if closed.State != model.SprintClosed || len(closed.Items) != 1 || closed.Items[0].ID != done.ID {
		t.Fatalf("closed: %+v", closed)
	}
	rec := ts.as(viewer, "GET", fmt.Sprintf("/api/items/%d", left.ID), nil)
	back := decodeAs[model.Item](t, rec)
	if back.Status != model.StatusReady || back.SprintID != 0 || back.Rank != 1 {
		t.Fatalf("the unfinished item: %+v", back)
	}
	if got, want := ts.backlog(shop.ID), []int64{left.ID, top.ID, done.ID}; !slices.Equal(got, want) {
		t.Fatalf("backlog %v, want %v", got, want)
	}
	ts.sprintAction(next.ID, "start")
}
