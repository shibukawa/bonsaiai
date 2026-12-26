package store

import "example.com/scrum/internal/model"

// CreateItem stores a new item.
func (m *Memory) CreateItem(it model.Item) (model.Item, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.products[it.ProductID]; !ok {
		return model.Item{}, notFound(kindProduct, it.ProductID)
	}
	it = cloneItem(it)
	it.ID = m.ids.next(kindItem)
	m.items[it.ID] = it
	return cloneItem(it), nil
}

// Item returns the item with the ID.
func (m *Memory) Item(id int64) (model.Item, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	it, ok := m.items[id]
	if !ok {
		return model.Item{}, notFound(kindItem, id)
	}
	return cloneItem(it), nil
}

// Items returns the items of a product.
func (m *Memory) Items(productID int64) []model.Item {
	m.mu.RLock()
	defer m.mu.RUnlock()
	items := sortedValues(m.items, func(it model.Item) bool { return it.ProductID == productID })
	for i := range items {
		items[i] = cloneItem(items[i])
	}
	return items
}

// UpdateItem replaces a stored item.
func (m *Memory) UpdateItem(it model.Item) error {
	return m.UpdateItems([]model.Item{it})
}

// UpdateItems replaces several stored items. If one of them is not stored, none is changed.
func (m *Memory) UpdateItems(items []model.Item) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, it := range items {
		if _, ok := m.items[it.ID]; !ok {
			return notFound(kindItem, it.ID)
		}
	}
	for _, it := range items {
		m.items[it.ID] = cloneItem(it)
	}
	return nil
}

// AddChange appends a change to its item's history.
func (m *Memory) AddChange(c model.Change) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.items[c.ItemID]; !ok {
		return notFound(kindItem, c.ItemID)
	}
	m.changes[c.ItemID] = append(m.changes[c.ItemID], c)
	return nil
}

// Changes returns an item's history.
func (m *Memory) Changes(itemID int64) []model.Change {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return append([]model.Change{}, m.changes[itemID]...)
}
