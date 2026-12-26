package api

import (
	"fmt"
	"net/http"
	"slices"
	"testing"

	"example.com/scrum/internal/model"
)

func TestBacklogByAssigneeAndKind(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	devID, masterID := ts.users[dev].ID, ts.users[master].ID
	cart := ts.item(shop.ID, map[string]any{"title": "Cart", "assignee_id": devID, "labels": []string{"ui"}})
	crash := ts.item(shop.ID, map[string]any{"title": "Crash", "kind": "bug", "assignee_id": devID})
	typo := ts.item(shop.ID, map[string]any{"title": "Typo", "kind": "bug"})
	upgrade := ts.item(shop.ID, map[string]any{"title": "Upgrade Go", "kind": "chore", "assignee_id": masterID})
	search := ts.item(shop.ID, map[string]any{"title": "Search", "assignee_id": devID, "labels": []string{"ui"}})
	leak := ts.item(shop.ID, map[string]any{"title": "Leak", "kind": "bug", "assignee_id": masterID})
	ts.item(ts.product("Blog").ID, map[string]any{"title": "Posts", "kind": "bug", "assignee_id": devID})
	ts.setStatus(crash.ID, model.StatusReady)
	ts.setStatus(upgrade.ID, model.StatusReady)
	wantStatus(t, ts.as(owner, "POST", fmt.Sprintf("/api/items/%d/move", leak.ID), map[string]any{"rank": 1}), http.StatusOK)

	tests := []struct {
		query string
		want  []int64
		total int
	}{
		{"", []int64{leak.ID, cart.ID, crash.ID, typo.ID, upgrade.ID, search.ID}, 6},
		{fmt.Sprintf("?assignee=%d", devID), []int64{cart.ID, crash.ID, search.ID}, 3},
		{fmt.Sprintf("?assignee=%d", masterID), []int64{leak.ID, upgrade.ID}, 2},
		{fmt.Sprintf("?assignee=%d", ts.users[owner].ID), nil, 0},
		{"?assignee=999", nil, 0},
		{"?kind=bug", []int64{leak.ID, crash.ID, typo.ID}, 3},
		{"?kind=chore", []int64{upgrade.ID}, 1},
		{"?kind=story", []int64{cart.ID, search.ID}, 2},
		{fmt.Sprintf("?kind=bug&assignee=%d", devID), []int64{crash.ID}, 1},
		{fmt.Sprintf("?kind=story&assignee=%d&label=ui&q=sea", devID), []int64{search.ID}, 1},
		{"?kind=bug&status=new", []int64{leak.ID, typo.ID}, 2},
		{fmt.Sprintf("?assignee=%d&status=ready", masterID), []int64{upgrade.ID}, 1},
		{"?kind=bug&limit=1&offset=1", []int64{crash.ID}, 3},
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
			if !slices.Equal(got, tt.want) || page.Total != tt.total {
				t.Fatalf("%v (total %d), want %v (total %d)", got, page.Total, tt.want, tt.total)
			}
		})
	}
	for _, q := range []string{"?kind=epic", "?kind=Bug", "?assignee=dana", "?kind=bug&assignee=x"} {
		t.Run(q, func(t *testing.T) {
			wantError(t, ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items%s", shop.ID, q), nil),
				http.StatusUnprocessableEntity, codeInvalid)
		})
	}
}
