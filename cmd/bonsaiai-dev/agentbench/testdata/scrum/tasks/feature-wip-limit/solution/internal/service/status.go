package service

import (
	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
)

// ChangeStatus moves an item along its workflow and records the move in its history:
//
//   - new to ready, for a story once it is estimated;
//   - ready to in_progress, or done back to in_progress, while it is in the active sprint;
//   - in_progress to done;
//   - anything to removed, by the product owner alone: the item leaves the ranking and its
//     sprint.
//
// Any other move is a conflict.
func (s *Service) ChangeStatus(actor model.User, id int64, to model.Status) (model.Item, error) {
	action := auth.ChangeStatus
	if to == model.StatusRemoved {
		action = auth.RemoveItems
	}
	if err := allow(actor, action); err != nil {
		return model.Item{}, err
	}
	if !to.Valid() {
		return model.Item{}, model.Invalid("status", "unknown status %q", to)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	it, err := s.store.Item(id)
	if err != nil {
		return model.Item{}, err
	}
	if err := s.checkTransition(it, to); err != nil {
		return model.Item{}, err
	}
	if to == model.StatusRemoved {
		return s.remove(it)
	}
	ch := s.setStatus(&it, to)
	if err := s.store.UpdateItem(it); err != nil {
		return model.Item{}, err
	}
	if err := s.store.AddChange(ch); err != nil {
		return model.Item{}, err
	}
	return it, nil
}

// checkTransition returns why an item may not go to a status, or nil if it may.
func (s *Service) checkTransition(it model.Item, to model.Status) error {
	if it.Status == to {
		return conflict("item %d is already %s", it.ID, to)
	}
	if !model.CanTransition(it.Status, to) {
		return conflict("item %d cannot go from %s to %s", it.ID, it.Status, to)
	}
	switch to {
	case model.StatusReady:
		if it.Kind == model.KindStory && !it.Estimated() {
			return conflict("story %d must be estimated before it is ready", it.ID)
		}
	case model.StatusInProgress:
		if it.SprintID == 0 {
			return conflict("item %d is in no sprint: plan it into the active sprint first", it.ID)
		}
		sp, err := s.store.Sprint(it.SprintID)
		if err != nil {
			return err
		}
		if sp.State != model.SprintActive {
			return conflict("item %d is in sprint %q, which is %s, not active", it.ID, sp.Name, sp.State)
		}
		return s.checkWIPLimit(it.ProductID)
	}
	return nil
}

// setStatus changes an item's status and returns the change to record.
func (s *Service) setStatus(it *model.Item, to model.Status) model.Change {
	ch := model.Change{ItemID: it.ID, From: it.Status, To: to, At: s.Now()}
	it.Status = to
	it.UpdatedAt = ch.At
	return ch
}

// remove takes an item out of its backlog: it becomes removed, loses its rank (the items
// below move up) and leaves its sprint.
func (s *Service) remove(it model.Item) (model.Item, error) {
	items := s.ranked(it.ProductID)
	others := make([]model.Item, 0, len(items))
	for _, o := range items {
		if o.ID != it.ID {
			others = append(others, o)
		}
	}
	changed := closeGap(others, it.Rank)
	ch := s.setStatus(&it, model.StatusRemoved)
	it.Rank = 0
	it.SprintID = 0
	if err := s.store.UpdateItems(append(changed, it)); err != nil {
		return model.Item{}, err
	}
	if err := s.store.AddChange(ch); err != nil {
		return model.Item{}, err
	}
	return it, nil
}

// checkWIPLimit returns why one more item of a product may not be in progress, or nil if it
// may.
func (s *Service) checkWIPLimit(productID int64) error {
	p, err := s.store.Product(productID)
	if err != nil {
		return err
	}
	if p.WIPLimit == 0 {
		return nil
	}
	n := 0
	for _, it := range s.store.Items(productID) {
		if it.Status == model.StatusInProgress {
			n++
		}
	}
	if n >= p.WIPLimit {
		return conflict("product %q already has %d items in progress, its WIP limit", p.Name, n)
	}
	return nil
}
