package api

import (
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"example.com/scrum/internal/model"
)

// blockedItem is the part of an item's JSON the feature adds.
type blockedItem struct {
	ID            int64        `json:"id"`
	Status        model.Status `json:"status"`
	Blocked       *bool        `json:"blocked"`
	BlockedReason *string      `json:"blocked_reason"`
}

func wantBlocked(t *testing.T, it blockedItem, blocked bool, reason string) {
	t.Helper()
	if it.Blocked == nil || it.BlockedReason == nil {
		t.Fatalf("item %d has no blocked or blocked_reason in its JSON", it.ID)
	}
	if *it.Blocked != blocked || *it.BlockedReason != reason {
		t.Fatalf("item %d: blocked %v, reason %q; want %v, %q", it.ID, *it.Blocked, *it.BlockedReason, blocked, reason)
	}
}

func TestBlockingAnItem(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	it := ts.item(shop.ID, map[string]any{"title": "Pay by card", "points": 5})
	path := fmt.Sprintf("/api/items/%d", it.ID)

	t.Run("new item", func(t *testing.T) {
		rec := ts.as(owner, "POST", fmt.Sprintf("/api/products/%d/items", shop.ID), map[string]any{"title": "Other"})
		wantStatus(t, rec, http.StatusCreated)
		wantBlocked(t, decodeAs[blockedItem](t, rec), false, "")
		rec = ts.as(viewer, "GET", path, nil)
		wantStatus(t, rec, http.StatusOK)
		wantBlocked(t, decodeAs[blockedItem](t, rec), false, "")
	})
	t.Run("block", func(t *testing.T) {
		rec := ts.as(owner, "PATCH", path, map[string]any{"blocked": true, "blocked_reason": "  Waiting for the keys "})
		wantStatus(t, rec, http.StatusOK)
		wantBlocked(t, decodeAs[blockedItem](t, rec), true, "Waiting for the keys")
		rec = ts.as(viewer, "GET", path, nil)
		wantStatus(t, rec, http.StatusOK)
		wantBlocked(t, decodeAs[blockedItem](t, rec), true, "Waiting for the keys")
		if got := decodeAs[model.Item](t, rec); got.Title != "Pay by card" || got.Points != 5 {
			t.Fatalf("blocking changed other fields: %+v", got)
		}
	})
	t.Run("other fields keep it blocked", func(t *testing.T) {
		rec := ts.as(owner, "PATCH", path, map[string]any{"title": "Pay by card or bank"})
		wantStatus(t, rec, http.StatusOK)
		wantBlocked(t, decodeAs[blockedItem](t, rec), true, "Waiting for the keys")
		rec = ts.as(owner, "PATCH", path, map[string]any{"blocked_reason": "Waiting for legal"})
		wantStatus(t, rec, http.StatusOK)
		wantBlocked(t, decodeAs[blockedItem](t, rec), true, "Waiting for legal")
	})
	t.Run("unblock clears the reason", func(t *testing.T) {
		rec := ts.as(owner, "PATCH", path, map[string]any{"blocked": false})
		wantStatus(t, rec, http.StatusOK)
		wantBlocked(t, decodeAs[blockedItem](t, rec), false, "")
	})
	t.Run("errors", func(t *testing.T) {
		wantError(t, ts.as(owner, "PATCH", path, map[string]any{"blocked": true, "blocked_reason": strings.Repeat("x", 201)}),
			http.StatusUnprocessableEntity, codeInvalid)
		wantError(t, ts.as(owner, "PATCH", path, map[string]any{"blocked": "yes"}), http.StatusUnprocessableEntity, codeInvalid)
		wantError(t, ts.as(dev, "PATCH", path, map[string]any{"blocked": true}), http.StatusForbidden, codeForbidden)
		rec := ts.as(viewer, "GET", path, nil)
		wantBlocked(t, decodeAs[blockedItem](t, rec), false, "")
	})
}

func TestBlockedItemCannotBeDone(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	sp := ts.sprint(shop.ID, "S1", 20)
	a := ts.readyItem(shop.ID, "A", 3)
	ts.plan(sp.ID, a.ID)
	ts.sprintAction(sp.ID, "start")
	ts.setStatus(a.ID, model.StatusInProgress)
	path := fmt.Sprintf("/api/items/%d", a.ID)
	status := path + "/status"

	wantStatus(t, ts.as(owner, "PATCH", path, map[string]any{"blocked": true, "blocked_reason": "Needs a decision"}), http.StatusOK)
	t.Run("blocked", func(t *testing.T) {
		wantError(t, ts.as(dev, "POST", status, map[string]any{"status": "done"}), http.StatusConflict, codeConflict)
		rec := ts.as(viewer, "GET", path, nil)
		if got := decodeAs[blockedItem](t, rec); got.Status != model.StatusInProgress {
			t.Fatalf("status %s after a refused move to done", got.Status)
		}
	})
	t.Run("unblocked", func(t *testing.T) {
		wantStatus(t, ts.as(owner, "PATCH", path, map[string]any{"blocked": false}), http.StatusOK)
		if got := ts.setStatus(a.ID, model.StatusDone); got.Status != model.StatusDone {
			t.Fatalf("status %s", got.Status)
		}
	})
	t.Run("other moves", func(t *testing.T) {
		b := ts.item(shop.ID, map[string]any{"title": "B", "points": 2})
		wantStatus(t, ts.as(owner, "PATCH", fmt.Sprintf("/api/items/%d", b.ID), map[string]any{"blocked": true}), http.StatusOK)
		if got := ts.setStatus(b.ID, model.StatusReady); got.Status != model.StatusReady {
			t.Fatalf("status %s", got.Status)
		}
	})
}

func TestBacklogBlockedFilter(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	a := ts.item(shop.ID, map[string]any{"title": "A", "labels": []string{"ui"}})
	b := ts.item(shop.ID, map[string]any{"title": "B", "points": 3})
	c := ts.item(shop.ID, map[string]any{"title": "C", "labels": []string{"ui"}})
	d := ts.item(shop.ID, map[string]any{"title": "D"})
	for _, it := range []model.Item{b, c} {
		wantStatus(t, ts.as(owner, "PATCH", fmt.Sprintf("/api/items/%d", it.ID), map[string]any{"blocked": true}), http.StatusOK)
	}
	ts.setStatus(b.ID, model.StatusReady)

	tests := []struct {
		query string
		want  []int64
	}{
		{"", []int64{a.ID, b.ID, c.ID, d.ID}},
		{"?blocked=true", []int64{b.ID, c.ID}},
		{"?blocked=false", []int64{a.ID, d.ID}},
		{"?blocked=true&label=ui", []int64{c.ID}},
		{"?blocked=true&status=ready", []int64{b.ID}},
		{"?blocked=false&limit=1&offset=1", []int64{d.ID}},
	}
	for _, tt := range tests {
		t.Run(tt.query, func(t *testing.T) {
			rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items%s", shop.ID, tt.query), nil)
			wantStatus(t, rec, http.StatusOK)
			page := decodeAs[itemsResponse](t, rec)
			var got []int64
			for _, it := range page.Items {
				got = append(got, it.ID)
			}
			if !slices.Equal(got, tt.want) {
				t.Fatalf("%v, want %v", got, tt.want)
			}
			if tt.query == "?blocked=false&limit=1&offset=1" && page.Total != 2 {
				t.Fatalf("total %d, want 2", page.Total)
			}
		})
	}
	t.Run("bad value", func(t *testing.T) {
		wantError(t, ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items?blocked=maybe", shop.ID), nil),
			http.StatusUnprocessableEntity, codeInvalid)
	})
}
