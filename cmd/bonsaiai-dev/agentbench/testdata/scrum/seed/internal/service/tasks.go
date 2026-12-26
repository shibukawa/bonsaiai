package service

import (
	"strings"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
)

// TaskInput is what a new task is made of.
type TaskInput struct {
	Title     string
	Remaining int
}

// TaskPatch is a change to a task: the fields that are not nil. A task marked done has no
// hours left, unless the same patch says otherwise (which is invalid).
type TaskPatch struct {
	Title     *string
	Done      *bool
	Remaining *int
}

// Tasks returns the tasks of an item.
func (s *Service) Tasks(actor model.User, itemID int64) ([]model.Task, error) {
	if err := allow(actor, auth.Read); err != nil {
		return nil, err
	}
	if _, err := s.store.Item(itemID); err != nil {
		return nil, err
	}
	return s.store.Tasks(itemID), nil
}

// CreateTask adds a task to an item that is not removed.
func (s *Service) CreateTask(actor model.User, itemID int64, in TaskInput) (model.Task, error) {
	if err := allow(actor, auth.ManageTasks); err != nil {
		return model.Task{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	it, err := s.store.Item(itemID)
	if err != nil {
		return model.Task{}, err
	}
	if it.Status == model.StatusRemoved {
		return model.Task{}, conflict("item %d is removed", itemID)
	}
	t := model.Task{ItemID: itemID, Title: strings.TrimSpace(in.Title), Remaining: in.Remaining}
	if err := t.Validate(); err != nil {
		return model.Task{}, err
	}
	return s.store.CreateTask(t)
}

// UpdateTask changes a task.
func (s *Service) UpdateTask(actor model.User, id int64, patch TaskPatch) (model.Task, error) {
	if err := allow(actor, auth.ManageTasks); err != nil {
		return model.Task{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	t, err := s.store.Task(id)
	if err != nil {
		return model.Task{}, err
	}
	if patch.Title != nil {
		t.Title = strings.TrimSpace(*patch.Title)
	}
	if patch.Remaining != nil {
		t.Remaining = *patch.Remaining
	}
	if patch.Done != nil {
		t.Done = *patch.Done
		if t.Done && patch.Remaining == nil {
			t.Remaining = 0
		}
	}
	if err := t.Validate(); err != nil {
		return model.Task{}, err
	}
	if err := s.store.UpdateTask(t); err != nil {
		return model.Task{}, err
	}
	return t, nil
}

// DeleteTask deletes a task.
func (s *Service) DeleteTask(actor model.User, id int64) error {
	if err := allow(actor, auth.ManageTasks); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.store.DeleteTask(id)
}
