package api

import (
	"fmt"
	"net/http"
	"testing"

	"example.com/scrum/internal/model"
)

func TestViewerMayNotComment(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	it := ts.item(shop.ID, map[string]any{"title": "Cart"})
	path := fmt.Sprintf("/api/items/%d/comments", it.ID)
	count := func() int {
		rec := ts.as(viewer, "GET", path, nil)
		wantStatus(t, rec, http.StatusOK)
		return len(decodeAs[commentsResponse](t, rec).Comments)
	}

	t.Run("viewer", func(t *testing.T) {
		wantError(t, ts.as(viewer, "POST", path, map[string]any{"body": "Looks great!"}), http.StatusForbidden, codeForbidden)
		if n := count(); n != 0 {
			t.Fatalf("%d comments after a viewer's was refused", n)
		}
	})
	for i, role := range []model.Role{dev, master, owner} {
		t.Run(string(role), func(t *testing.T) {
			wantStatus(t, ts.as(role, "POST", path, map[string]any{"body": "From the " + string(role)}), http.StatusCreated)
			if n := count(); n != i+1 {
				t.Fatalf("%d comments, want %d", n, i+1)
			}
		})
	}
}
