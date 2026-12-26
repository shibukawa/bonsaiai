package store

import "example.com/scrum/internal/model"

// CreateSprint stores a new sprint.
func (m *Memory) CreateSprint(s model.Sprint) (model.Sprint, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.products[s.ProductID]; !ok {
		return model.Sprint{}, notFound(kindProduct, s.ProductID)
	}
	s.ID = m.ids.next(kindSprint)
	m.sprints[s.ID] = s
	return s, nil
}

// Sprint returns the sprint with the ID.
func (m *Memory) Sprint(id int64) (model.Sprint, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	s, ok := m.sprints[id]
	if !ok {
		return model.Sprint{}, notFound(kindSprint, id)
	}
	return s, nil
}

// Sprints returns the sprints of a product.
func (m *Memory) Sprints(productID int64) []model.Sprint {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return sortedValues(m.sprints, func(s model.Sprint) bool { return s.ProductID == productID })
}

// UpdateSprint replaces a stored sprint.
func (m *Memory) UpdateSprint(s model.Sprint) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.sprints[s.ID]; !ok {
		return notFound(kindSprint, s.ID)
	}
	m.sprints[s.ID] = s
	return nil
}
