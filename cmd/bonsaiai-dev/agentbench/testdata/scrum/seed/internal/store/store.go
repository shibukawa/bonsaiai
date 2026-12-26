// Package store keeps the service's records. Store is what the service asks of it; Memory
// keeps them in memory and SaveFile and LoadFile write and read all of them as one JSON file.
package store

import (
	"errors"

	"example.com/scrum/internal/model"
)

// Errors a Store returns, wrapped with what was looked for.
var (
	// ErrNotFound is returned when no record has the ID (or key) asked for.
	ErrNotFound = errors.New("not found")
	// ErrDuplicate is returned when a record would take a key another one has.
	ErrDuplicate = errors.New("already exists")
)

// Store keeps the records. Create methods give the record its ID and return it as stored;
// lists are in ID order unless a method says otherwise. Every value returned is a copy, which
// the caller may change freely.
type Store interface {
	CreateUser(u model.User) (model.User, error)
	User(id int64) (model.User, error)
	UserByEmail(email string) (model.User, error)
	Users() []model.User

	CreateProduct(p model.Product) (model.Product, error)
	Product(id int64) (model.Product, error)
	Products() []model.Product
	UpdateProduct(p model.Product) error
	// DeleteProduct deletes a product and everything of it: items, sprints, tasks, comments
	// and status changes.
	DeleteProduct(id int64) error

	CreateItem(it model.Item) (model.Item, error)
	Item(id int64) (model.Item, error)
	// Items returns the items of a product.
	Items(productID int64) []model.Item
	UpdateItem(it model.Item) error
	// UpdateItems stores several items at once: all of them, or none if one is missing.
	UpdateItems(items []model.Item) error

	CreateSprint(s model.Sprint) (model.Sprint, error)
	Sprint(id int64) (model.Sprint, error)
	// Sprints returns the sprints of a product.
	Sprints(productID int64) []model.Sprint
	UpdateSprint(s model.Sprint) error

	CreateTask(t model.Task) (model.Task, error)
	Task(id int64) (model.Task, error)
	// Tasks returns the tasks of an item.
	Tasks(itemID int64) []model.Task
	UpdateTask(t model.Task) error
	DeleteTask(id int64) error

	CreateComment(c model.Comment) (model.Comment, error)
	// Comments returns the comments of an item, oldest first.
	Comments(itemID int64) []model.Comment

	// AddChange appends a change to its item's history.
	AddChange(c model.Change) error
	// Changes returns an item's history, in the order the changes were added.
	Changes(itemID int64) []model.Change
}
