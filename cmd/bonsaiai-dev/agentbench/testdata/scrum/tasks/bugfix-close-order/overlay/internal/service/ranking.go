package service

import (
	"cmp"
	"slices"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
)

// The ranking of a product's backlog: every item but those removed has a rank, from 1 at the
// top to n at the bottom, without gaps.

// ranked returns a product's ranked items, the top first.
func (s *Service) ranked(productID int64) []model.Item {
	var out []model.Item
	for _, it := range s.store.Items(productID) {
		if it.Ranked() {
			out = append(out, it)
		}
	}
	slices.SortFunc(out, byRank)
	return out
}

func byRank(a, b model.Item) int {
	return cmp.Or(cmp.Compare(a.Rank, b.Rank), cmp.Compare(a.ID, b.ID))
}

// MoveItem puts an item at a rank of its backlog. The items between its old place and the new
// one move by one place to make room.
func (s *Service) MoveItem(actor model.User, id int64, rank int) (model.Item, error) {
	if err := allow(actor, auth.RankItems); err != nil {
		return model.Item{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	it, err := s.store.Item(id)
	if err != nil {
		return model.Item{}, err
	}
	if !it.Ranked() {
		return model.Item{}, conflict("item %d is removed and has no rank", id)
	}
	items := s.ranked(it.ProductID)
	if rank < 1 || rank > len(items) {
		return model.Item{}, model.Invalid("rank", "must be between 1 and %d", len(items))
	}
	if rank == it.Rank {
		return it, nil
	}
	changed := shift(items, it.Rank, rank)
	now := s.Now()
	for i := range changed {
		if changed[i].ID == id {
			changed[i].UpdatedAt = now
			it = changed[i]
		}
	}
	if err := s.store.UpdateItems(changed); err != nil {
		return model.Item{}, err
	}
	return it, nil
}

// shift moves the item at rank from to rank to, in items ranked 1..n, and moves those
// between by one place toward the place it left. It changes items in place and returns
// those whose rank changed.
func shift(items []model.Item, from, to int) []model.Item {
	var changed []model.Item
	for i := range items {
		it := &items[i]
		switch {
		case it.Rank == from:
			it.Rank = to
		case to < from && it.Rank >= to && it.Rank < from: // moving up: those passed go down
			it.Rank++
		case to > from && it.Rank > from && it.Rank <= to: // moving down: those passed go up
			it.Rank--
		default:
			continue
		}
		changed = append(changed, *it)
	}
	return changed
}

// closeGap moves up by one place the items ranked below rank, the place of an item that
// leaves the ranking. It changes items in place and returns those it moved.
func closeGap(items []model.Item, rank int) []model.Item {
	var changed []model.Item
	for i := range items {
		if items[i].Rank > rank {
			items[i].Rank--
			changed = append(changed, items[i])
		}
	}
	return changed
}

// liftToTop returns items, which are in rank order, with those that lift picks first (in the
// order they were) and the others after them, ranked again from 1.
func liftToTop(items []model.Item, lift func(model.Item) bool) []model.Item {
	order := make([]model.Item, 0, len(items))
	for _, it := range items {
		if lift(it) {
			order = slices.Insert(order, 0, it)
		}
	}
	for _, it := range items {
		if !lift(it) {
			order = append(order, it)
		}
	}
	for i := range order {
		order[i].Rank = i + 1
	}
	return order
}
