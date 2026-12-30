package service

import (
	"errors"
	"strings"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/report"
	"example.com/scrum/internal/store"
)

// ItemInput is what a new item is made of. An empty Kind is a story.
type ItemInput struct {
	Title       string
	Description string
	Kind        model.Kind
	Points      int
	Labels      []string
	AssigneeID  int64
}

// ItemPatch is a change to an item: the fields that are not nil. Its status, rank and sprint
// change by their own methods.
type ItemPatch struct {
	Title       *string
	Description *string
	Kind        *model.Kind
	Points      *int
	Labels      *[]string
	AssigneeID  *int64
	// Blocked marks the item blocked or not; unblocking clears BlockedReason.
	Blocked       *bool
	BlockedReason *string
}

// Item returns the item with the ID.
func (s *Service) Item(actor model.User, id int64) (model.Item, error) {
	if err := allow(actor, auth.Read); err != nil {
		return model.Item{}, err
	}
	return s.store.Item(id)
}

// CreateItem adds an item to the bottom of a product's backlog, in status new.
func (s *Service) CreateItem(actor model.User, productID int64, in ItemInput) (model.Item, error) {
	if err := allow(actor, auth.ManageItems); err != nil {
		return model.Item{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := s.store.Product(productID); err != nil {
		return model.Item{}, err
	}
	if in.Kind == "" {
		in.Kind = model.KindStory
	}
	now := s.Now()
	it := model.Item{
		ProductID:   productID,
		Title:       strings.TrimSpace(in.Title),
		Description: in.Description,
		Kind:        in.Kind,
		Status:      model.StatusNew,
		Points:      in.Points,
		AssigneeID:  in.AssigneeID,
		Labels:      in.Labels,
		CreatedAt:   now,
		UpdatedAt:   now,
	}
	if err := s.checkItem(&it); err != nil {
		return model.Item{}, err
	}
	it.Rank = len(s.ranked(productID)) + 1
	return s.store.CreateItem(it)
}

// UpdateItem changes an item's fields. A story that is past new must stay estimated, and the
// points of an item in a sprint must leave the sprint within its capacity.
func (s *Service) UpdateItem(actor model.User, id int64, patch ItemPatch) (model.Item, error) {
	if err := allow(actor, auth.ManageItems); err != nil {
		return model.Item{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	it, err := s.store.Item(id)
	if err != nil {
		return model.Item{}, err
	}
	if it.Status == model.StatusRemoved {
		return model.Item{}, conflict("item %d is removed", id)
	}
	oldPoints := it.Points
	applyItemPatch(&it, patch)
	if err := s.checkItem(&it); err != nil {
		return model.Item{}, err
	}
	if it.Kind == model.KindStory && it.Status != model.StatusNew && !it.Estimated() {
		return model.Item{}, conflict("a story that is %s must stay estimated", it.Status)
	}
	if it.Points != oldPoints && it.SprintID != 0 {
		if err := s.checkCapacityChange(it, it.Points-oldPoints); err != nil {
			return model.Item{}, err
		}
	}
	it.UpdatedAt = s.Now()
	if err := s.store.UpdateItem(it); err != nil {
		return model.Item{}, err
	}
	return it, nil
}

// DeleteItem removes an item from its backlog: it is kept, in status removed.
func (s *Service) DeleteItem(actor model.User, id int64) (model.Item, error) {
	return s.ChangeStatus(actor, id, model.StatusRemoved)
}

func applyItemPatch(it *model.Item, p ItemPatch) {
	if p.Title != nil {
		it.Title = strings.TrimSpace(*p.Title)
	}
	if p.Description != nil {
		it.Description = *p.Description
	}
	if p.Kind != nil {
		it.Kind = *p.Kind
	}
	if p.Points != nil {
		it.Points = *p.Points
	}
	if p.Labels != nil {
		it.Labels = *p.Labels
	}
	if p.AssigneeID != nil {
		it.AssigneeID = *p.AssigneeID
	}
	if p.BlockedReason != nil {
		it.BlockedReason = strings.TrimSpace(*p.BlockedReason)
	}
	if p.Blocked != nil {
		it.Blocked = *p.Blocked
	}
	if !it.Blocked {
		it.BlockedReason = ""
	}
}

// checkItem validates an item a user wrote, normalizing its labels, and checks its assignee.
func (s *Service) checkItem(it *model.Item) error {
	if err := it.Validate(); err != nil {
		return err
	}
	labels, err := model.NormalizeLabels(it.Labels)
	if err != nil {
		return err
	}
	it.Labels = labels
	return s.checkAssignee(it.AssigneeID)
}

// checkAssignee checks that an item may be assigned to the user with the ID (0: nobody).
func (s *Service) checkAssignee(id int64) error {
	if id == 0 {
		return nil
	}
	u, err := s.store.User(id)
	if errors.Is(err, store.ErrNotFound) {
		return model.Invalid("assignee_id", "no user has ID %d", id)
	}
	if err != nil {
		return err
	}
	if u.Role == model.RoleViewer {
		return model.Invalid("assignee_id", "%s is a viewer and cannot be assigned work", u.Name)
	}
	return nil
}

// checkCapacityChange checks that the sprint of an item stays within its capacity when the
// item's points grow by delta.
func (s *Service) checkCapacityChange(it model.Item, delta int) error {
	sp, err := s.store.Sprint(it.SprintID)
	if err != nil {
		return err
	}
	if !sp.Open() || delta <= 0 {
		return nil
	}
	committed := report.CommittedPoints(s.store.Items(it.ProductID), sp.ID) + delta
	if committed > sp.Capacity {
		return conflict("sprint %q would have %d points, over its capacity of %d", sp.Name, committed, sp.Capacity)
	}
	return nil
}
