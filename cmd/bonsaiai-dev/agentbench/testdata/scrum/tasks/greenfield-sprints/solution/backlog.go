package scrum

import "slices"

// backlog is the items and their order. Its methods are called with the service's lock held.
type backlog struct {
	items  map[int]*Item
	order  []int // ids, rank 1 first
	nextID int
}

func newBacklog() *backlog {
	return &backlog{items: map[int]*Item{}, nextID: 1}
}

func (b *backlog) get(id int) (*Item, error) {
	it, ok := b.items[id]
	if !ok {
		return nil, notFound("no such item")
	}
	return it, nil
}

// renumber sets the ranks from the order.
func (b *backlog) renumber() {
	for i, id := range b.order {
		b.items[id].Rank = i + 1
	}
}

func (b *backlog) add(it *Item) {
	it.ID = b.nextID
	b.nextID++
	b.items[it.ID] = it
	b.order = append(b.order, it.ID)
	b.renumber()
}

func (b *backlog) remove(id int) {
	delete(b.items, id)
	b.order = slices.DeleteFunc(b.order, func(x int) bool { return x == id })
	b.renumber()
}

// move puts the item id at rank (1-based).
func (b *backlog) move(id, rank int) error {
	if rank < 1 || rank > len(b.order) {
		return invalid("rank must be between 1 and the number of items")
	}
	b.order = slices.DeleteFunc(b.order, func(x int) bool { return x == id })
	b.order = slices.Insert(b.order, rank-1, id)
	b.renumber()
	return nil
}

// toTop moves the items ids to the top, in the order they have in the backlog.
func (b *backlog) toTop(ids []int) {
	top := map[int]bool{}
	for _, id := range ids {
		top[id] = true
	}
	var first, rest []int
	for _, id := range b.order {
		if top[id] {
			first = append(first, id)
		} else {
			rest = append(rest, id)
		}
	}
	b.order = append(first, rest...)
	b.renumber()
}

// list is the items in rank order, of the status if it is not empty.
func (b *backlog) list(status string) []Item {
	out := []Item{}
	for _, id := range b.order {
		if it := b.items[id]; status == "" || it.Status == status {
			out = append(out, *it)
		}
	}
	return out
}
