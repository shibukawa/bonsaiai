package api

import (
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	"example.com/scrum/internal/model"
)

func TestCreateAndGetItem(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	first := ts.item(shop.ID, map[string]any{"title": "Cart"})
	second := ts.item(shop.ID, map[string]any{
		"title": "Crash on checkout", "kind": "bug", "points": 3,
		"labels": []string{"Checkout"}, "assignee_id": ts.users[dev].ID,
	})
	if first.Rank != 1 || second.Rank != 2 || first.Kind != model.KindStory || first.Status != model.StatusNew {
		t.Fatalf("created %+v and %+v", first, second)
	}
	if !slices.Equal(second.Labels, []string{"checkout"}) || second.AssigneeID != ts.users[dev].ID {
		t.Fatalf("created %+v", second)
	}

	rec := ts.as(viewer, "GET", fmt.Sprintf("/api/items/%d", second.ID), nil)
	wantStatus(t, rec, http.StatusOK)
	if got := decodeAs[model.Item](t, rec); got.Title != "Crash on checkout" || got.ProductID != shop.ID {
		t.Fatalf("got %+v", got)
	}
	if body := rec.Body.String(); !strings.Contains(body, `"labels": [`) || !strings.Contains(body, `"sprint_id": 0`) {
		t.Fatalf("item JSON lacks fields: %s", body)
	}
	if rec := ts.as(viewer, "GET", fmt.Sprintf("/api/items/%d", first.ID), nil); !strings.Contains(rec.Body.String(), `"labels": []`) {
		t.Fatalf("an item without labels: %s", rec.Body)
	}
}

func TestCreateItemErrors(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	path := fmt.Sprintf("/api/products/%d/items", shop.ID)
	tests := []struct {
		role   model.Role
		body   any
		status int
		field  string
	}{
		{owner, map[string]any{"title": ""}, http.StatusUnprocessableEntity, "title"},
		{owner, map[string]any{"title": "x", "points": 4}, http.StatusUnprocessableEntity, "points"},
		{owner, map[string]any{"title": "x", "points": "five"}, http.StatusUnprocessableEntity, "points"},
		{owner, map[string]any{"title": "x", "kind": "epic"}, http.StatusUnprocessableEntity, "kind"},
		{owner, map[string]any{"title": "x", "assignee_id": 99}, http.StatusUnprocessableEntity, "assignee_id"},
		{owner, map[string]any{"title": "x", "status": "done"}, http.StatusBadRequest, ""},
		{owner, `{"title": `, http.StatusBadRequest, ""},
		{dev, map[string]any{"title": "x"}, http.StatusForbidden, ""},
	}
	for _, tt := range tests {
		rec := ts.as(tt.role, "POST", path, tt.body)
		wantStatus(t, rec, tt.status)
		if e := decodeAs[errorBody](t, rec).Error; e.Field != tt.field {
			t.Errorf("%v: field %q, want %q", tt.body, e.Field, tt.field)
		}
	}
	wantError(t, ts.as(owner, "POST", "/api/products/999/items", map[string]any{"title": "x"}), http.StatusNotFound, codeNotFound)
}

func TestUpdateItem(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	it := ts.item(shop.ID, map[string]any{"title": "Cart", "labels": []string{"ui"}})
	path := fmt.Sprintf("/api/items/%d", it.ID)

	ts.clock.Advance(time.Minute)
	rec := ts.as(owner, "PATCH", path, map[string]any{"points": 8, "description": "Keep picks"})
	wantStatus(t, rec, http.StatusOK)
	got := decodeAs[model.Item](t, rec)
	if got.Points != 8 || got.Description != "Keep picks" || got.Title != "Cart" || !slices.Equal(got.Labels, []string{"ui"}) {
		t.Fatalf("patched %+v", got)
	}
	if !got.UpdatedAt.After(got.CreatedAt) {
		t.Fatalf("UpdatedAt %v is not after CreatedAt %v", got.UpdatedAt, got.CreatedAt)
	}
	wantError(t, ts.as(dev, "PATCH", path, map[string]any{"title": "x"}), http.StatusForbidden, codeForbidden)
	wantError(t, ts.as(owner, "PATCH", path, map[string]any{"rank": 1}), http.StatusBadRequest, codeBadRequest)

	ts.setStatus(it.ID, model.StatusReady)
	wantError(t, ts.as(owner, "PATCH", path, map[string]any{"points": 0}), http.StatusConflict, codeConflict)
}

func TestListItems(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	cart := ts.item(shop.ID, map[string]any{"title": "Cart", "labels": []string{"ui"}})
	pay := ts.item(shop.ID, map[string]any{"title": "Payment", "points": 5, "description": "Cards first"})
	search := ts.item(shop.ID, map[string]any{"title": "Search", "labels": []string{"ui"}})
	ts.item(ts.product("Blog").ID, map[string]any{"title": "Posts"})
	ts.setStatus(pay.ID, model.StatusReady)

	tests := []struct {
		query string
		want  []int64
	}{
		{"", []int64{cart.ID, pay.ID, search.ID}},
		{"?status=ready", []int64{pay.ID}},
		{"?label=ui", []int64{cart.ID, search.ID}},
		{"?q=cards", []int64{pay.ID}},
		{"?q=CART&label=ui", []int64{cart.ID}},
		{"?limit=2", []int64{cart.ID, pay.ID}},
		{"?limit=2&offset=2", []int64{search.ID}},
		{"?offset=1", []int64{pay.ID, search.ID}},
	}
	for _, tt := range tests {
		rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items%s", shop.ID, tt.query), nil)
		wantStatus(t, rec, http.StatusOK)
		var got []int64
		for _, it := range decodeAs[itemsResponse](t, rec).Items {
			got = append(got, it.ID)
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%q: %v, want %v", tt.query, got, tt.want)
		}
	}

	rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items?limit=1&offset=1", shop.ID), nil)
	if page := decodeAs[itemsResponse](t, rec); page.Total != 3 || page.Limit != 1 || page.Offset != 1 {
		t.Fatalf("page = %+v", page)
	}
	for _, q := range []string{"?status=doing", "?limit=x", "?limit=1000", "?offset=-1"} {
		wantError(t, ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items%s", shop.ID, q), nil),
			http.StatusUnprocessableEntity, codeInvalid)
	}
}

func TestMoveItem(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	a := ts.item(shop.ID, map[string]any{"title": "A"})
	b := ts.item(shop.ID, map[string]any{"title": "B"})
	c := ts.item(shop.ID, map[string]any{"title": "C"})
	d := ts.item(shop.ID, map[string]any{"title": "D"})

	rec := ts.as(owner, "POST", fmt.Sprintf("/api/items/%d/move", c.ID), map[string]any{"rank": 1})
	wantStatus(t, rec, http.StatusOK)
	if moved := decodeAs[model.Item](t, rec); moved.Rank != 1 {
		t.Fatalf("moved to rank %d", moved.Rank)
	}
	if got, want := ts.backlog(shop.ID), []int64{c.ID, a.ID, b.ID, d.ID}; !slices.Equal(got, want) {
		t.Fatalf("backlog %v, want %v", got, want)
	}
	rec = ts.as(owner, "POST", fmt.Sprintf("/api/items/%d/move", d.ID), map[string]any{"rank": 3})
	wantStatus(t, rec, http.StatusOK)
	if got, want := ts.backlog(shop.ID), []int64{c.ID, a.ID, d.ID, b.ID}; !slices.Equal(got, want) {
		t.Fatalf("backlog %v, want %v", got, want)
	}

	path := fmt.Sprintf("/api/items/%d/move", a.ID)
	wantError(t, ts.as(owner, "POST", path, map[string]any{"rank": 0}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(owner, "POST", path, map[string]any{"rank": 5}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(master, "POST", path, map[string]any{"rank": 1}), http.StatusForbidden, codeForbidden)
	wantError(t, ts.as(owner, "POST", "/api/items/999/move", map[string]any{"rank": 1}), http.StatusNotFound, codeNotFound)
}

func TestItemStatus(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	sp := ts.sprint(shop.ID, "S1", 20)
	story := ts.readyItem(shop.ID, "Cart", 5)
	unestimated := ts.item(shop.ID, map[string]any{"title": "Search"})
	path := func(id int64) string { return fmt.Sprintf("/api/items/%d/status", id) }

	wantError(t, ts.as(dev, "POST", path(story.ID), map[string]any{"status": "in_progress"}), http.StatusConflict, codeConflict)
	ts.plan(sp.ID, story.ID)
	ts.sprintAction(sp.ID, "start")
	if got := ts.setStatus(story.ID, model.StatusInProgress); got.Status != model.StatusInProgress {
		t.Fatalf("status %s", got.Status)
	}
	ts.setStatus(story.ID, model.StatusDone)

	wantError(t, ts.as(dev, "POST", path(unestimated.ID), map[string]any{"status": "ready"}), http.StatusConflict, codeConflict)
	wantError(t, ts.as(dev, "POST", path(unestimated.ID), map[string]any{"status": "doing"}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(dev, "POST", path(unestimated.ID), map[string]any{}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(viewer, "POST", path(unestimated.ID), map[string]any{"status": "ready"}), http.StatusForbidden, codeForbidden)
	wantError(t, ts.as(dev, "POST", path(unestimated.ID), map[string]any{"status": "removed"}), http.StatusForbidden, codeForbidden)

	rec := ts.as(owner, "POST", path(unestimated.ID), map[string]any{"status": "removed"})
	wantStatus(t, rec, http.StatusOK)
	if got := decodeAs[model.Item](t, rec); got.Status != model.StatusRemoved || got.Rank != 0 {
		t.Fatalf("removed %+v", got)
	}
}

func TestDeleteItem(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	a := ts.item(shop.ID, map[string]any{"title": "A"})
	b := ts.item(shop.ID, map[string]any{"title": "B"})
	c := ts.item(shop.ID, map[string]any{"title": "C"})
	wantError(t, ts.as(master, "DELETE", fmt.Sprintf("/api/items/%d", b.ID), nil), http.StatusForbidden, codeForbidden)
	wantStatus(t, ts.as(owner, "DELETE", fmt.Sprintf("/api/items/%d", b.ID), nil), http.StatusNoContent)
	if got, want := ts.backlog(shop.ID), []int64{a.ID, c.ID}; !slices.Equal(got, want) {
		t.Fatalf("backlog %v, want %v", got, want)
	}
	rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items?status=removed", shop.ID), nil)
	if items := decodeAs[itemsResponse](t, rec).Items; len(items) != 1 || items[0].ID != b.ID {
		t.Fatalf("removed items %+v", items)
	}
	wantError(t, ts.as(owner, "DELETE", fmt.Sprintf("/api/items/%d", b.ID), nil), http.StatusConflict, codeConflict)
}
