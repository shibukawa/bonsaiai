package api

import (
	"fmt"
	"net/http"
	"slices"
	"testing"

	"example.com/scrum/internal/model"
)

func TestClosedSprintReturnsItemsInOrder(t *testing.T) {
	titles := func(ts *testServer, productID int64) []string {
		rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items", productID), nil)
		wantStatus(t, rec, http.StatusOK)
		var out []string
		for i, it := range decodeAs[itemsResponse](t, rec).Items {
			if it.Rank != i+1 {
				t.Fatalf("%s has rank %d at place %d", it.Title, it.Rank, i+1)
			}
			out = append(out, it.Title)
		}
		return out
	}
	tests := []struct {
		name    string
		backlog []string
		planned []string
		done    []string
		want    []string
	}{
		{"two left over", []string{"A", "B", "C", "D"}, []string{"B", "C", "D"}, []string{"D"},
			[]string{"B", "C", "A", "D"}},
		{"three left over", []string{"A", "B", "C", "D", "E"}, []string{"B", "D", "E"}, nil,
			[]string{"B", "D", "E", "A", "C"}},
		{"started and ready", []string{"A", "B", "C", "D", "E"}, []string{"A", "C", "E"}, []string{"C"},
			[]string{"A", "E", "B", "C", "D"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := newTestServer(t)
			shop := ts.product("Shop")
			ids := map[string]int64{}
			for _, title := range tt.backlog {
				ids[title] = ts.readyItem(shop.ID, title, 2).ID
			}
			sp := ts.sprint(shop.ID, "S1", 40)
			for _, title := range tt.planned {
				ts.plan(sp.ID, ids[title])
			}
			ts.sprintAction(sp.ID, "start")
			ts.setStatus(ids[tt.planned[0]], model.StatusInProgress)
			for _, title := range tt.done {
				if title != tt.planned[0] {
					ts.setStatus(ids[title], model.StatusInProgress)
				}
				ts.setStatus(ids[title], model.StatusDone)
			}
			ts.sprintAction(sp.ID, "close")
			if got := titles(ts, shop.ID); !slices.Equal(got, tt.want) {
				t.Fatalf("backlog after close %v, want %v", got, tt.want)
			}
		})
	}
}
