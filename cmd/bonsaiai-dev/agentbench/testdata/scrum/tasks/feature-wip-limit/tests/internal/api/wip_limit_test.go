package api

import (
	"fmt"
	"net/http"
	"testing"

	"example.com/scrum/internal/model"
)

// wipProduct is the part of a product's JSON the feature adds.
type wipProduct struct {
	ID       int64 `json:"id"`
	WIPLimit *int  `json:"wip_limit"`
}

func wantWIPLimit(t *testing.T, p wipProduct, want int) {
	t.Helper()
	if p.WIPLimit == nil || *p.WIPLimit != want {
		t.Fatalf("product %d: wip_limit %v, want %d", p.ID, p.WIPLimit, want)
	}
}

func TestProductWIPLimitField(t *testing.T) {
	ts := newTestServer(t)
	var id int64
	t.Run("create", func(t *testing.T) {
		rec := ts.as(owner, "POST", "/api/products", map[string]any{"name": "Shop", "wip_limit": 2})
		wantStatus(t, rec, http.StatusCreated)
		p := decodeAs[wipProduct](t, rec)
		wantWIPLimit(t, p, 2)
		id = p.ID
		rec = ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d", id), nil)
		wantStatus(t, rec, http.StatusOK)
		wantWIPLimit(t, decodeAs[wipProduct](t, rec), 2)
	})
	t.Run("default", func(t *testing.T) {
		rec := ts.as(owner, "POST", "/api/products", map[string]any{"name": "Blog"})
		wantStatus(t, rec, http.StatusCreated)
		wantWIPLimit(t, decodeAs[wipProduct](t, rec), 0)
	})
	t.Run("change", func(t *testing.T) {
		rec := ts.as(owner, "PATCH", fmt.Sprintf("/api/products/%d", id), map[string]any{"wip_limit": 3})
		wantStatus(t, rec, http.StatusOK)
		wantWIPLimit(t, decodeAs[wipProduct](t, rec), 3)
		rec = ts.as(owner, "PATCH", fmt.Sprintf("/api/products/%d", id), map[string]any{"name": "Shop 2"})
		wantStatus(t, rec, http.StatusOK)
		wantWIPLimit(t, decodeAs[wipProduct](t, rec), 3)
		rec = ts.as(viewer, "GET", "/api/products", nil)
		wantStatus(t, rec, http.StatusOK)
		list := decodeAs[struct {
			Products []wipProduct `json:"products"`
		}](t, rec).Products
		if len(list) != 2 || list[0].WIPLimit == nil || *list[0].WIPLimit != 3 {
			t.Fatalf("products %s", rec.Body)
		}
	})
	t.Run("negative", func(t *testing.T) {
		wantError(t, ts.as(owner, "POST", "/api/products", map[string]any{"name": "X", "wip_limit": -1}),
			http.StatusUnprocessableEntity, codeInvalid)
		wantError(t, ts.as(owner, "PATCH", fmt.Sprintf("/api/products/%d", id), map[string]any{"wip_limit": -2}),
			http.StatusUnprocessableEntity, codeInvalid)
	})
}

func TestWIPLimitStopsStartingWork(t *testing.T) {
	// setup makes a product with the limit and n ready items in its active sprint.
	setup := func(t *testing.T, limit, n int) (*testServer, int64, []model.Item) {
		ts := newTestServer(t)
		rec := ts.as(owner, "POST", "/api/products", map[string]any{"name": "Shop", "wip_limit": limit})
		wantStatus(t, rec, http.StatusCreated)
		shop := decodeAs[model.Product](t, rec)
		sp := ts.sprint(shop.ID, "S1", 40)
		var items []model.Item
		for i := range n {
			it := ts.readyItem(shop.ID, fmt.Sprintf("Story %d", i+1), 2)
			ts.plan(sp.ID, it.ID)
			items = append(items, it)
		}
		ts.sprintAction(sp.ID, "start")
		return ts, shop.ID, items
	}
	start := func(ts *testServer, it model.Item) wipResult {
		rec := ts.as(dev, "POST", fmt.Sprintf("/api/items/%d/status", it.ID), map[string]any{"status": "in_progress"})
		return wipResult{rec.Code, rec.Body.String()}
	}

	t.Run("at the limit", func(t *testing.T) {
		ts, _, items := setup(t, 2, 3)
		ts.setStatus(items[0].ID, model.StatusInProgress)
		ts.setStatus(items[1].ID, model.StatusInProgress)
		wantError(t, ts.as(dev, "POST", fmt.Sprintf("/api/items/%d/status", items[2].ID), map[string]any{"status": "in_progress"}),
			http.StatusConflict, codeConflict)
		rec := ts.as(viewer, "GET", fmt.Sprintf("/api/items/%d", items[2].ID), nil)
		if got := decodeAs[model.Item](t, rec); got.Status != model.StatusReady {
			t.Fatalf("status %s after a refused start", got.Status)
		}
		ts.setStatus(items[0].ID, model.StatusDone)
		if r := start(ts, items[2]); r.code != http.StatusOK {
			t.Fatalf("start after one is done: %d %s", r.code, r.body)
		}
	})
	t.Run("reopening counts", func(t *testing.T) {
		ts, _, items := setup(t, 1, 2)
		ts.setStatus(items[0].ID, model.StatusInProgress)
		ts.setStatus(items[0].ID, model.StatusDone)
		ts.setStatus(items[1].ID, model.StatusInProgress)
		if r := start(ts, items[0]); r.code != http.StatusConflict {
			t.Fatalf("reopening past the limit: %d %s", r.code, r.body)
		}
	})
	t.Run("raised limit", func(t *testing.T) {
		ts, shopID, items := setup(t, 1, 2)
		ts.setStatus(items[0].ID, model.StatusInProgress)
		if r := start(ts, items[1]); r.code != http.StatusConflict {
			t.Fatalf("start past the limit: %d %s", r.code, r.body)
		}
		wantStatus(t, ts.as(owner, "PATCH", fmt.Sprintf("/api/products/%d", shopID), map[string]any{"wip_limit": 2}), http.StatusOK)
		if r := start(ts, items[1]); r.code != http.StatusOK {
			t.Fatalf("start after the limit was raised: %d %s", r.code, r.body)
		}
	})
	t.Run("no limit", func(t *testing.T) {
		ts, _, items := setup(t, 0, 4)
		for _, it := range items {
			if r := start(ts, it); r.code != http.StatusOK {
				t.Fatalf("start without a limit: %d %s", r.code, r.body)
			}
		}
	})
	t.Run("other products", func(t *testing.T) {
		ts, _, items := setup(t, 1, 1)
		other := ts.product("Blog")
		sp := ts.sprint(other.ID, "B1", 40)
		var posts []model.Item
		for i := range 2 {
			it := ts.readyItem(other.ID, fmt.Sprintf("Post %d", i), 2)
			ts.plan(sp.ID, it.ID)
			posts = append(posts, it)
		}
		ts.sprintAction(sp.ID, "start")
		for _, it := range posts {
			ts.setStatus(it.ID, model.StatusInProgress)
		}
		if r := start(ts, items[0]); r.code != http.StatusOK {
			t.Fatalf("start: %d %s", r.code, r.body)
		}
	})
}

// wipResult is the status code and body of a response.
type wipResult struct {
	code int
	body string
}
