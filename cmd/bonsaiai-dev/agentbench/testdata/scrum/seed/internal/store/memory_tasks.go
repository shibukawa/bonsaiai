package store

import "example.com/scrum/internal/model"

// CreateTask stores a new task.
func (m *Memory) CreateTask(t model.Task) (model.Task, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.items[t.ItemID]; !ok {
		return model.Task{}, notFound(kindItem, t.ItemID)
	}
	t.ID = m.ids.next(kindTask)
	m.tasks[t.ID] = t
	return t, nil
}

// Task returns the task with the ID.
func (m *Memory) Task(id int64) (model.Task, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	t, ok := m.tasks[id]
	if !ok {
		return model.Task{}, notFound(kindTask, id)
	}
	return t, nil
}

// Tasks returns the tasks of an item.
func (m *Memory) Tasks(itemID int64) []model.Task {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return sortedValues(m.tasks, func(t model.Task) bool { return t.ItemID == itemID })
}

// UpdateTask replaces a stored task.
func (m *Memory) UpdateTask(t model.Task) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.tasks[t.ID]; !ok {
		return notFound(kindTask, t.ID)
	}
	m.tasks[t.ID] = t
	return nil
}

// DeleteTask deletes a task.
func (m *Memory) DeleteTask(id int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.tasks[id]; !ok {
		return notFound(kindTask, id)
	}
	delete(m.tasks, id)
	return nil
}

// CreateComment stores a new comment.
func (m *Memory) CreateComment(c model.Comment) (model.Comment, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.items[c.ItemID]; !ok {
		return model.Comment{}, notFound(kindItem, c.ItemID)
	}
	c.ID = m.ids.next(kindComment)
	m.comments[c.ID] = c
	return c, nil
}

// Comments returns the comments of an item, oldest first (IDs grow with time).
func (m *Memory) Comments(itemID int64) []model.Comment {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return sortedValues(m.comments, func(c model.Comment) bool { return c.ItemID == itemID })
}
