package service

import (
	"testing"

	"example.com/scrum/internal/model"
)

func ids(items []model.Item) []int64 {
	out := []int64{}
	for _, it := range items {
		out = append(out, it.ID)
	}
	return out
}

func equalIDs(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestListItems(t *testing.T) {
	f := newFixture(t)
	mk := func(title, desc string, labels ...string) model.Item {
		return must[model.Item](t)(f.svc.CreateItem(f.owner, f.product.ID, ItemInput{
			Title: title, Description: desc, Points: 3, Labels: labels,
		}))
	}
	cart := mk("Cart", "Keep what the shopper picked", "ui", "checkout")
	pay := mk("Payment", "Card and invoice", "checkout")
	search := mk("Search", "Find products by name", "ui")
	gone := mk("Wishlist", "", "ui")
	must[model.Item](t)(f.svc.DeleteItem(f.owner, gone.ID))
	f.status(pay, model.StatusReady)
	must[model.Item](t)(f.svc.MoveItem(f.owner, search.ID, 1))

	tests := []struct {
		name string
		q    ItemQuery
		want []int64
	}{
		{"all, by rank", ItemQuery{}, []int64{search.ID, cart.ID, pay.ID}},
		{"by status", ItemQuery{Status: model.StatusNew}, []int64{search.ID, cart.ID}},
		{"removed", ItemQuery{Status: model.StatusRemoved}, []int64{gone.ID}},
		{"by label", ItemQuery{Label: " UI"}, []int64{search.ID, cart.ID}},
		{"by text in title", ItemQuery{Q: "pay"}, []int64{pay.ID}},
		{"by text in description", ItemQuery{Q: "SHOPPER"}, []int64{cart.ID}},
		{"label and status", ItemQuery{Label: "checkout", Status: model.StatusReady}, []int64{pay.ID}},
		{"nothing", ItemQuery{Q: "refund"}, []int64{}},
	}
	for _, tt := range tests {
		p := must[ItemPage](t)(f.svc.ListItems(f.viewer, f.product.ID, tt.q))
		if got := ids(p.Items); !equalIDs(got, tt.want) {
			t.Errorf("%s: %v, want %v", tt.name, got, tt.want)
		}
		if p.Total != len(tt.want) || p.Limit != DefaultLimit {
			t.Errorf("%s: total %d, limit %d", tt.name, p.Total, p.Limit)
		}
	}
}

func TestListItemsPages(t *testing.T) {
	f := newFixture(t)
	var all []int64
	for _, title := range []string{"A", "B", "C", "D", "E"} {
		all = append(all, f.item(title, 0).ID)
	}
	tests := []struct {
		limit, offset int
		want          []int64
	}{
		{2, 0, all[0:2]},
		{2, 2, all[2:4]},
		{2, 4, all[4:5]},
		{10, 1, all[1:5]},
	}
	for _, tt := range tests {
		p := must[ItemPage](t)(f.svc.ListItems(f.viewer, f.product.ID, ItemQuery{Limit: tt.limit, Offset: tt.offset}))
		if got := ids(p.Items); !equalIDs(got, tt.want) || p.Total != 5 || p.Offset != tt.offset {
			t.Errorf("limit %d offset %d: %v (total %d), want %v", tt.limit, tt.offset, got, p.Total, tt.want)
		}
	}
}

func TestListItemsInvalid(t *testing.T) {
	f := newFixture(t)
	tests := []struct {
		q     ItemQuery
		field string
	}{
		{ItemQuery{Status: "doing"}, "status"},
		{ItemQuery{Limit: -1}, "limit"},
		{ItemQuery{Limit: MaxLimit + 1}, "limit"},
		{ItemQuery{Offset: -3}, "offset"},
	}
	for _, tt := range tests {
		_, err := f.svc.ListItems(f.viewer, f.product.ID, tt.q)
		wantInvalid(t, err, tt.field)
	}
}
