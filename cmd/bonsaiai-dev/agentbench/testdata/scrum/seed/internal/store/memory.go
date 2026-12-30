package store

import (
	"fmt"
	"sync"

	"example.com/scrum/internal/model"
)

// Memory is a Store that keeps everything in maps. It is safe for use by several goroutines.
type Memory struct {
	mu       sync.RWMutex
	ids      sequence
	users    map[int64]model.User
	products map[int64]model.Product
	items    map[int64]model.Item
	sprints  map[int64]model.Sprint
	tasks    map[int64]model.Task
	comments map[int64]model.Comment
	changes  map[int64][]model.Change // by item
}

var _ Store = (*Memory)(nil)

// NewMemory returns an empty store.
func NewMemory() *Memory {
	return &Memory{
		ids:      sequence{},
		users:    map[int64]model.User{},
		products: map[int64]model.Product{},
		items:    map[int64]model.Item{},
		sprints:  map[int64]model.Sprint{},
		tasks:    map[int64]model.Task{},
		comments: map[int64]model.Comment{},
		changes:  map[int64][]model.Change{},
	}
}

// notFound returns ErrNotFound wrapped with the record looked for.
func notFound(kind string, id int64) error {
	return fmt.Errorf("%s %d: %w", kind, id, ErrNotFound)
}

// CreateUser stores a new user. Two users may not have the same email address.
func (m *Memory) CreateUser(u model.User) (model.User, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	u.Email = model.NormalizeEmail(u.Email)
	for _, other := range m.users {
		if other.Email == u.Email {
			return model.User{}, fmt.Errorf("user with email %s: %w", u.Email, ErrDuplicate)
		}
	}
	u.ID = m.ids.next(kindUser)
	m.users[u.ID] = u
	return u, nil
}

// User returns the user with the ID.
func (m *Memory) User(id int64) (model.User, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	u, ok := m.users[id]
	if !ok {
		return model.User{}, notFound(kindUser, id)
	}
	return u, nil
}

// UserByEmail returns the user with the address, compared as model.NormalizeEmail writes it.
func (m *Memory) UserByEmail(email string) (model.User, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	email = model.NormalizeEmail(email)
	for _, u := range m.users {
		if u.Email == email {
			return u, nil
		}
	}
	return model.User{}, fmt.Errorf("user with email %s: %w", email, ErrNotFound)
}

// Users returns every user.
func (m *Memory) Users() []model.User {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return sortedValues(m.users, nil)
}

// CreateProduct stores a new product.
func (m *Memory) CreateProduct(p model.Product) (model.Product, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	p.ID = m.ids.next(kindProduct)
	m.products[p.ID] = p
	return p, nil
}

// Product returns the product with the ID.
func (m *Memory) Product(id int64) (model.Product, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	p, ok := m.products[id]
	if !ok {
		return model.Product{}, notFound(kindProduct, id)
	}
	return p, nil
}

// Products returns every product.
func (m *Memory) Products() []model.Product {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return sortedValues(m.products, nil)
}

// UpdateProduct replaces a stored product.
func (m *Memory) UpdateProduct(p model.Product) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.products[p.ID]; !ok {
		return notFound(kindProduct, p.ID)
	}
	m.products[p.ID] = p
	return nil
}

// DeleteProduct deletes a product and every record that belongs to it.
func (m *Memory) DeleteProduct(id int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.products[id]; !ok {
		return notFound(kindProduct, id)
	}
	for itemID, it := range m.items {
		if it.ProductID != id {
			continue
		}
		for taskID, t := range m.tasks {
			if t.ItemID == itemID {
				delete(m.tasks, taskID)
			}
		}
		for commentID, c := range m.comments {
			if c.ItemID == itemID {
				delete(m.comments, commentID)
			}
		}
		delete(m.changes, itemID)
		delete(m.items, itemID)
	}
	for sprintID, s := range m.sprints {
		if s.ProductID == id {
			delete(m.sprints, sprintID)
		}
	}
	delete(m.products, id)
	return nil
}
