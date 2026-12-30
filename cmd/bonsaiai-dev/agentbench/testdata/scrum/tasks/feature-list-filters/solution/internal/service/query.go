package service

import (
	"slices"
	"strings"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
)

// Limits of a page of items.
const (
	DefaultLimit = 50
	MaxLimit     = 200
)

// ItemQuery picks the items of a backlog to list. Its zero value lists the first page of the
// backlog, in rank order.
type ItemQuery struct {
	// Status keeps the items in that status. Removed items are listed only when asked for,
	// in the order they were created.
	Status model.Status
	// Label keeps the items that carry it.
	Label string
	// Q keeps the items whose title or description holds it, regardless of case.
	Q string
	// AssigneeID keeps the items assigned to the user with the ID (0: any).
	AssigneeID int64
	// Kind keeps the items of that kind.
	Kind model.Kind
	// Limit is the most items of the page (DefaultLimit if 0); Offset is how many of those
	// picked come before it.
	Limit  int
	Offset int
}

// ItemPage is a page of a backlog.
type ItemPage struct {
	Items  []model.Item
	Total  int // the items picked, on every page
	Limit  int
	Offset int
}

func (q *ItemQuery) normalize() error {
	if q.Status != "" && !q.Status.Valid() {
		return model.Invalid("status", "unknown status %q", q.Status)
	}
	if q.Kind != "" && !q.Kind.Valid() {
		return model.Invalid("kind", "must be one of story, bug, chore")
	}
	if q.AssigneeID < 0 {
		return model.Invalid("assignee", "must not be negative")
	}
	if q.Limit == 0 {
		q.Limit = DefaultLimit
	}
	if q.Limit < 0 || q.Limit > MaxLimit {
		return model.Invalid("limit", "must be between 1 and %d", MaxLimit)
	}
	if q.Offset < 0 {
		return model.Invalid("offset", "must not be negative")
	}
	q.Label = strings.ToLower(strings.TrimSpace(q.Label))
	q.Q = strings.ToLower(strings.TrimSpace(q.Q))
	return nil
}

// ListItems returns a page of a product's backlog.
func (s *Service) ListItems(actor model.User, productID int64, q ItemQuery) (ItemPage, error) {
	if err := allow(actor, auth.Read); err != nil {
		return ItemPage{}, err
	}
	if err := q.normalize(); err != nil {
		return ItemPage{}, err
	}
	if _, err := s.store.Product(productID); err != nil {
		return ItemPage{}, err
	}
	var items []model.Item
	if q.Status == model.StatusRemoved {
		items = s.store.Items(productID) // in ID order
	} else {
		items = s.ranked(productID)
	}
	picked := slices.DeleteFunc(items, func(it model.Item) bool { return !q.matches(it) })
	return ItemPage{
		Items:  page(picked, q.Offset, q.Limit),
		Total:  len(picked),
		Limit:  q.Limit,
		Offset: q.Offset,
	}, nil
}

// matches reports whether an item is one the query picks.
func (q ItemQuery) matches(it model.Item) bool {
	if q.Status != "" && it.Status != q.Status {
		return false
	}
	if q.Status == "" && it.Status == model.StatusRemoved {
		return false
	}
	if q.Label != "" && !it.HasLabel(q.Label) {
		return false
	}
	if q.AssigneeID != 0 && it.AssigneeID != q.AssigneeID {
		return false
	}
	if q.Kind != "" && it.Kind != q.Kind {
		return false
	}
	if q.Q != "" && !strings.Contains(strings.ToLower(it.Title), q.Q) &&
		!strings.Contains(strings.ToLower(it.Description), q.Q) {
		return false
	}
	return true
}

// page returns the elements of xs from offset, at most limit of them. Past the end, it
// returns an empty slice.
func page[T any](xs []T, offset, limit int) []T {
	if offset >= len(xs) {
		return []T{}
	}
	end := min(offset+limit, len(xs))
	return xs[offset:end]
}
