package api

import (
	"encoding/csv"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"example.com/scrum/internal/model"
)

// csvRows reads a CSV export, checking its status, type and header.
func csvRows(t *testing.T, ts *testServer, role model.Role, path string) [][]string {
	t.Helper()
	rec := ts.as(role, "GET", path, nil)
	wantStatus(t, rec, http.StatusOK)
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/csv") {
		t.Fatalf("Content-Type %q, want text/csv", ct)
	}
	rows, err := csv.NewReader(strings.NewReader(rec.Body.String())).ReadAll()
	if err != nil {
		t.Fatalf("not CSV: %v\n%s", err, rec.Body)
	}
	if len(rows) == 0 || !slices.Equal(rows[0], []string{"id", "rank", "title", "kind", "status", "points", "sprint_id"}) {
		t.Fatalf("header %v\n%s", rows, rec.Body)
	}
	return rows[1:]
}

func TestExportBacklogCSV(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	cart := ts.item(shop.ID, map[string]any{"title": "Cart", "labels": []string{"ui"}})
	crash := ts.item(shop.ID, map[string]any{"title": `Crash on "save", sometimes`, "kind": "bug"})
	pay := ts.readyItem(shop.ID, "Pay", 5)
	chore := ts.item(shop.ID, map[string]any{"title": "Upgrade Go", "kind": "chore", "points": 2})
	sp := ts.sprint(shop.ID, "S1", 20)
	ts.plan(sp.ID, pay.ID)
	wantStatus(t, ts.as(owner, "POST", fmt.Sprintf("/api/items/%d/move", pay.ID), map[string]any{"rank": 1}), http.StatusOK)
	path := fmt.Sprintf("/api/products/%d/items.csv", shop.ID)
	row := func(it model.Item, rank int, status model.Status, points int, sprint int64) []string {
		return []string{fmt.Sprint(it.ID), fmt.Sprint(rank), it.Title, string(it.Kind), string(status),
			fmt.Sprint(points), fmt.Sprint(sprint)}
	}

	t.Run("backlog", func(t *testing.T) {
		got := csvRows(t, ts, viewer, path)
		want := [][]string{
			row(pay, 1, model.StatusReady, 5, sp.ID),
			row(cart, 2, model.StatusNew, 0, 0),
			row(crash, 3, model.StatusNew, 0, 0),
			row(chore, 4, model.StatusNew, 2, 0),
		}
		if !slices.EqualFunc(got, want, slices.Equal) {
			t.Fatalf("rows\n%v\nwant\n%v", got, want)
		}
	})
	t.Run("quoting", func(t *testing.T) {
		rec := ts.as(viewer, "GET", path, nil)
		if !strings.Contains(rec.Body.String(), `"Crash on ""save"", sometimes"`) {
			t.Fatalf("title not quoted:\n%s", rec.Body)
		}
	})
	t.Run("filters", func(t *testing.T) {
		tests := []struct {
			query string
			want  []int64
		}{
			{"?status=ready", []int64{pay.ID}},
			{"?label=ui", []int64{cart.ID}},
			{"?q=crash", []int64{crash.ID}},
			{"?limit=2", []int64{pay.ID, cart.ID}},
			{"?limit=2&offset=2", []int64{crash.ID, chore.ID}},
			{"?status=done", nil},
		}
		for _, tt := range tests {
			var got []int64
			for _, r := range csvRows(t, ts, dev, path+tt.query) {
				var id int64
				fmt.Sscan(r[0], &id)
				got = append(got, id)
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("%s: %v, want %v", tt.query, got, tt.want)
			}
		}
	})
	t.Run("empty product", func(t *testing.T) {
		if rows := csvRows(t, ts, owner, fmt.Sprintf("/api/products/%d/items.csv", ts.product("Blog").ID)); len(rows) != 0 {
			t.Fatalf("rows %v", rows)
		}
	})
	t.Run("errors", func(t *testing.T) {
		wantError(t, ts.do("", "GET", path, nil), http.StatusUnauthorized, codeUnauthorized)
		wantError(t, ts.as(viewer, "GET", "/api/products/999/items.csv", nil), http.StatusNotFound, codeNotFound)
		wantError(t, ts.as(viewer, "GET", path+"?status=doing", nil), http.StatusUnprocessableEntity, codeInvalid)
		wantError(t, ts.as(viewer, "GET", path+"?limit=x", nil), http.StatusUnprocessableEntity, codeInvalid)
	})
}
