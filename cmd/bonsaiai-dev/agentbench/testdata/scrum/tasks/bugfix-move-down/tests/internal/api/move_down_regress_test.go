package api

import (
	"fmt"
	"net/http"
	"slices"
	"testing"

	"example.com/scrum/internal/model"
)

func TestMoveItemDownTheBacklog(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	byTitle := map[string]int64{}
	for _, title := range []string{"A", "B", "C", "D", "E"} {
		byTitle[title] = ts.item(shop.ID, map[string]any{"title": title}).ID
	}
	titles := func() ([]string, []int) {
		rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items", shop.ID), nil)
		wantStatus(t, rec, http.StatusOK)
		var names []string
		var ranks []int
		for _, it := range decodeAs[itemsResponse](t, rec).Items {
			names = append(names, it.Title)
			ranks = append(ranks, it.Rank)
		}
		return names, ranks
	}
	steps := []struct {
		move string
		rank int
		want []string
	}{
		{"A", 3, []string{"B", "C", "A", "D", "E"}},
		{"B", 5, []string{"C", "A", "D", "E", "B"}},
		{"C", 2, []string{"A", "C", "D", "E", "B"}},
		{"D", 4, []string{"A", "C", "E", "D", "B"}},
	}
	for _, st := range steps {
		t.Run(fmt.Sprintf("%s to %d", st.move, st.rank), func(t *testing.T) {
			rec := ts.as(owner, "POST", fmt.Sprintf("/api/items/%d/move", byTitle[st.move]), map[string]any{"rank": st.rank})
			wantStatus(t, rec, http.StatusOK)
			if moved := decodeAs[model.Item](t, rec); moved.Rank != st.rank {
				t.Fatalf("moved to rank %d, want %d", moved.Rank, st.rank)
			}
			names, ranks := titles()
			if !slices.Equal(names, st.want) {
				t.Fatalf("backlog %v, want %v", names, st.want)
			}
			if !slices.Equal(ranks, []int{1, 2, 3, 4, 5}) {
				t.Fatalf("ranks %v, want [1 2 3 4 5]", ranks)
			}
		})
	}
}
