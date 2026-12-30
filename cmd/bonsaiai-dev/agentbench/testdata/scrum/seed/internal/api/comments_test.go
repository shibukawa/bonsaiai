package api

import (
	"fmt"
	"net/http"
	"testing"

	"example.com/scrum/internal/model"
)

func TestComments(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	it := ts.item(shop.ID, map[string]any{"title": "Cart"})
	path := fmt.Sprintf("/api/items/%d/comments", it.ID)

	for _, role := range []model.Role{dev, master, owner} {
		rec := ts.as(role, "POST", path, map[string]any{"body": "From the " + string(role)})
		wantStatus(t, rec, http.StatusCreated)
		if c := decodeAs[model.Comment](t, rec); c.AuthorID != ts.users[role].ID || c.ItemID != it.ID {
			t.Fatalf("created %+v", c)
		}
	}
	rec := ts.as(viewer, "GET", path, nil)
	wantStatus(t, rec, http.StatusOK)
	comments := decodeAs[commentsResponse](t, rec).Comments
	if len(comments) != 3 || comments[0].Body != "From the developer" {
		t.Fatalf("comments = %+v", comments)
	}
	wantError(t, ts.as(dev, "POST", path, map[string]any{"body": ""}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(dev, "POST", "/api/items/999/comments", map[string]any{"body": "x"}), http.StatusNotFound, codeNotFound)
}
