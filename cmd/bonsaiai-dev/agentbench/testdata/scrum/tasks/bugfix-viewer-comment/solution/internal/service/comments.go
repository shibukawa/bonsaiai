package service

import (
	"strings"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
)

// Comments returns the comments on an item, oldest first.
func (s *Service) Comments(actor model.User, itemID int64) ([]model.Comment, error) {
	if err := allow(actor, auth.Read); err != nil {
		return nil, err
	}
	if _, err := s.store.Item(itemID); err != nil {
		return nil, err
	}
	return s.store.Comments(itemID), nil
}

// AddComment adds a comment by actor to an item that is not removed.
func (s *Service) AddComment(actor model.User, itemID int64, body string) (model.Comment, error) {
	if err := allow(actor, auth.Comment); err != nil {
		return model.Comment{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	it, err := s.store.Item(itemID)
	if err != nil {
		return model.Comment{}, err
	}
	if it.Status == model.StatusRemoved {
		return model.Comment{}, conflict("item %d is removed", itemID)
	}
	c := model.Comment{ItemID: itemID, AuthorID: actor.ID, Body: strings.TrimSpace(body), CreatedAt: s.Now()}
	if err := c.Validate(); err != nil {
		return model.Comment{}, err
	}
	return s.store.CreateComment(c)
}
