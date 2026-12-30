package api

import (
	"fmt"
	"net/http"
	"testing"

	"example.com/scrum/internal/model"
)

func TestProducts(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	if shop.ID == 0 || shop.Name != "Shop" || !shop.CreatedAt.Equal(start) {
		t.Fatalf("created %+v", shop)
	}
	blog := ts.product("Blog")

	rec := ts.as(viewer, "GET", "/api/products", nil)
	wantStatus(t, rec, http.StatusOK)
	if list := decodeAs[productsResponse](t, rec).Products; len(list) != 2 || list[0].ID != shop.ID {
		t.Fatalf("products = %+v", list)
	}

	path := fmt.Sprintf("/api/products/%d", blog.ID)
	rec = ts.as(owner, "PATCH", path, map[string]any{"description": "Posts and pages"})
	wantStatus(t, rec, http.StatusOK)
	if p := decodeAs[model.Product](t, rec); p.Name != "Blog" || p.Description != "Posts and pages" {
		t.Fatalf("patched %+v", p)
	}
	rec = ts.as(viewer, "GET", path, nil)
	wantStatus(t, rec, http.StatusOK)

	wantStatus(t, ts.as(owner, "DELETE", path, nil), http.StatusNoContent)
	wantError(t, ts.as(viewer, "GET", path, nil), http.StatusNotFound, codeNotFound)
	if ts.changes != 4 {
		t.Fatalf("OnChange called %d times, want 4 (two creates, a patch, a delete)", ts.changes)
	}
}

func TestProductErrors(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	path := fmt.Sprintf("/api/products/%d", shop.ID)
	wantError(t, ts.as(master, "POST", "/api/products", map[string]any{"name": "X"}), http.StatusForbidden, codeForbidden)
	wantError(t, ts.as(owner, "POST", "/api/products", map[string]any{"name": ""}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(owner, "PATCH", path, map[string]any{"name": 7}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(dev, "DELETE", path, nil), http.StatusForbidden, codeForbidden)
	wantError(t, ts.as(viewer, "GET", "/api/products/999", nil), http.StatusNotFound, codeNotFound)
	wantError(t, ts.as(viewer, "GET", "/api/products/abc", nil), http.StatusNotFound, codeNotFound)
	if ts.changes != 1 {
		t.Fatalf("OnChange called %d times, want 1: failures change nothing", ts.changes)
	}
}
