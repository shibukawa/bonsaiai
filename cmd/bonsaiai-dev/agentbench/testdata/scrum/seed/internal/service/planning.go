package service

import (
	"slices"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/report"
)

// AddToSprint plans an item into a sprint. The item must be of the sprint's product, ready
// (or in progress) and in no sprint; the sprint must be planned or active and stay within
// its capacity.
func (s *Service) AddToSprint(actor model.User, sprintID, itemID int64) (model.Item, error) {
	if err := allow(actor, auth.ManageSprints); err != nil {
		return model.Item{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	sp, err := s.store.Sprint(sprintID)
	if err != nil {
		return model.Item{}, err
	}
	it, err := s.store.Item(itemID)
	if err != nil {
		return model.Item{}, err
	}
	if err := s.checkPlanning(sp, it); err != nil {
		return model.Item{}, err
	}
	it.SprintID = sp.ID
	it.UpdatedAt = s.Now()
	if err := s.store.UpdateItem(it); err != nil {
		return model.Item{}, err
	}
	return it, nil
}

// checkPlanning returns why an item may not go into a sprint, or nil if it may.
func (s *Service) checkPlanning(sp model.Sprint, it model.Item) error {
	switch {
	case it.ProductID != sp.ProductID:
		return conflict("item %d is of another product than sprint %q", it.ID, sp.Name)
	case !sp.Open():
		return conflict("sprint %q is closed", sp.Name)
	case it.SprintID == sp.ID:
		return conflict("item %d is already in sprint %q", it.ID, sp.Name)
	case it.SprintID != 0:
		return conflict("item %d is already in sprint %d", it.ID, it.SprintID)
	case it.Status != model.StatusReady && it.Status != model.StatusInProgress:
		return conflict("item %d is %s: only a ready item can be planned", it.ID, it.Status)
	}
	committed := report.CommittedPoints(s.store.Items(sp.ProductID), sp.ID)
	if committed+it.Points > sp.Capacity {
		return conflict("sprint %q would have %d points, over its capacity of %d",
			sp.Name, committed+it.Points, sp.Capacity)
	}
	return nil
}

// RemoveFromSprint takes an item out of a sprint that is not closed, back to the backlog
// alone. Only an item not yet started may leave: one in progress or done stays.
func (s *Service) RemoveFromSprint(actor model.User, sprintID, itemID int64) (model.Item, error) {
	if err := allow(actor, auth.ManageSprints); err != nil {
		return model.Item{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	sp, err := s.store.Sprint(sprintID)
	if err != nil {
		return model.Item{}, err
	}
	it, err := s.store.Item(itemID)
	if err != nil {
		return model.Item{}, err
	}
	switch {
	case it.SprintID != sp.ID:
		return model.Item{}, conflict("item %d is not in sprint %q", it.ID, sp.Name)
	case !sp.Open():
		return model.Item{}, conflict("sprint %q is closed", sp.Name)
	case it.Status != model.StatusReady:
		return model.Item{}, conflict("item %d is %s and stays in its sprint", it.ID, it.Status)
	}
	it.SprintID = 0
	it.UpdatedAt = s.Now()
	if err := s.store.UpdateItem(it); err != nil {
		return model.Item{}, err
	}
	return it, nil
}

// SprintItems returns the items planned into a sprint, in backlog order.
func (s *Service) SprintItems(actor model.User, sprintID int64) ([]model.Item, error) {
	if err := allow(actor, auth.Read); err != nil {
		return nil, err
	}
	sp, err := s.store.Sprint(sprintID)
	if err != nil {
		return nil, err
	}
	return s.itemsOf(sp), nil
}

// itemsOf returns the items of a sprint, in backlog order.
func (s *Service) itemsOf(sp model.Sprint) []model.Item {
	items := []model.Item{}
	for _, it := range s.store.Items(sp.ProductID) {
		if it.SprintID == sp.ID && it.Status != model.StatusRemoved {
			items = append(items, it)
		}
	}
	slices.SortFunc(items, byRank)
	return items
}
