package api

import (
	"fmt"
	"net/http"
	"testing"
)

func TestBacklogPagePastTheEnd(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	for _, title := range []string{"A", "B", "C"} {
		ts.item(shop.ID, map[string]any{"title": title})
	}
	empty := ts.product("Empty")
	tests := []struct {
		product int64
		query   string
		items   int
		total   int
		limit   int
		offset  int
	}{
		{shop.ID, "?offset=2", 1, 3, 50, 2},
		{shop.ID, "?offset=3", 0, 3, 50, 3},
		{shop.ID, "?limit=2&offset=4", 0, 3, 2, 4},
		{shop.ID, "?offset=10", 0, 3, 50, 10},
		{empty.ID, "?offset=5", 0, 0, 50, 5},
	}
	for _, tt := range tests {
		t.Run(tt.query, func(t *testing.T) {
			rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items%s", tt.product, tt.query), nil)
			wantStatus(t, rec, http.StatusOK)
			page := decodeAs[itemsResponse](t, rec)
			if page.Items == nil || len(page.Items) != tt.items || page.Total != tt.total ||
				page.Limit != tt.limit || page.Offset != tt.offset {
				t.Fatalf("page %+v (%s), want %d items, total %d, limit %d, offset %d",
					page, rec.Body, tt.items, tt.total, tt.limit, tt.offset)
			}
		})
	}
}
