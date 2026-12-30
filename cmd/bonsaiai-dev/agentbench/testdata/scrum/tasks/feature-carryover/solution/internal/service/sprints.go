package service

import (
	"cmp"
	"slices"
	"strings"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/report"
)

// SprintInput is what a new sprint is made of.
type SprintInput struct {
	Name     string
	Goal     string
	Start    model.Date
	End      model.Date
	Capacity int
}

// SprintPatch is a change to a sprint: the fields that are not nil.
type SprintPatch struct {
	Name     *string
	Goal     *string
	Start    *model.Date
	End      *model.Date
	Capacity *int
}

// Sprints returns the sprints of a product, by their start date.
func (s *Service) Sprints(actor model.User, productID int64) ([]model.Sprint, error) {
	if err := allow(actor, auth.Read); err != nil {
		return nil, err
	}
	if _, err := s.store.Product(productID); err != nil {
		return nil, err
	}
	sprints := s.store.Sprints(productID)
	slices.SortFunc(sprints, func(a, b model.Sprint) int {
		return cmp.Or(a.Start.Start().Compare(b.Start.Start()), cmp.Compare(a.ID, b.ID))
	})
	return sprints, nil
}

// Sprint returns the sprint with the ID.
func (s *Service) Sprint(actor model.User, id int64) (model.Sprint, error) {
	if err := allow(actor, auth.Read); err != nil {
		return model.Sprint{}, err
	}
	return s.store.Sprint(id)
}

// CreateSprint adds a planned sprint to a product.
func (s *Service) CreateSprint(actor model.User, productID int64, in SprintInput) (model.Sprint, error) {
	if err := allow(actor, auth.ManageSprints); err != nil {
		return model.Sprint{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := s.store.Product(productID); err != nil {
		return model.Sprint{}, err
	}
	sp := model.Sprint{
		ProductID: productID,
		Name:      strings.TrimSpace(in.Name),
		Goal:      in.Goal,
		Start:     in.Start,
		End:       in.End,
		State:     model.SprintPlanned,
		Capacity:  in.Capacity,
	}
	if err := sp.Validate(); err != nil {
		return model.Sprint{}, err
	}
	return s.store.CreateSprint(sp)
}

// UpdateSprint changes a sprint that is not closed. Its capacity may not drop below the
// points already planned into it.
func (s *Service) UpdateSprint(actor model.User, id int64, patch SprintPatch) (model.Sprint, error) {
	if err := allow(actor, auth.ManageSprints); err != nil {
		return model.Sprint{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	sp, err := s.store.Sprint(id)
	if err != nil {
		return model.Sprint{}, err
	}
	if sp.State == model.SprintClosed {
		return model.Sprint{}, conflict("sprint %q is closed", sp.Name)
	}
	if patch.Name != nil {
		sp.Name = strings.TrimSpace(*patch.Name)
	}
	if patch.Goal != nil {
		sp.Goal = *patch.Goal
	}
	if patch.Start != nil {
		sp.Start = *patch.Start
	}
	if patch.End != nil {
		sp.End = *patch.End
	}
	if patch.Capacity != nil {
		sp.Capacity = *patch.Capacity
	}
	if err := sp.Validate(); err != nil {
		return model.Sprint{}, err
	}
	if committed := report.CommittedPoints(s.store.Items(sp.ProductID), sp.ID); committed > sp.Capacity {
		return model.Sprint{}, conflict("sprint %q already has %d points, more than a capacity of %d",
			sp.Name, committed, sp.Capacity)
	}
	if err := s.store.UpdateSprint(sp); err != nil {
		return model.Sprint{}, err
	}
	return sp, nil
}

// StartSprint makes a planned sprint active. A product has one active sprint at a time.
func (s *Service) StartSprint(actor model.User, id int64) (model.Sprint, error) {
	if err := allow(actor, auth.ManageSprints); err != nil {
		return model.Sprint{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	sp, err := s.store.Sprint(id)
	if err != nil {
		return model.Sprint{}, err
	}
	if sp.State != model.SprintPlanned {
		return model.Sprint{}, conflict("sprint %q is %s: only a planned sprint can start", sp.Name, sp.State)
	}
	if active, ok := s.activeSprint(sp.ProductID); ok {
		return model.Sprint{}, conflict("sprint %q of this product is already active", active.Name)
	}
	sp.State = model.SprintActive
	if err := s.store.UpdateSprint(sp); err != nil {
		return model.Sprint{}, err
	}
	return sp, nil
}

// CloseSprint closes an active sprint. Its items that are not done go back to the backlog:
// out of the sprint, ready, and at the top of the ranking in the order they had.
func (s *Service) CloseSprint(actor model.User, id int64) (model.Sprint, error) {
	if err := allow(actor, auth.ManageSprints); err != nil {
		return model.Sprint{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	sp, err := s.store.Sprint(id)
	if err != nil {
		return model.Sprint{}, err
	}
	if sp.State != model.SprintActive {
		return model.Sprint{}, conflict("sprint %q is %s: only an active sprint can close", sp.Name, sp.State)
	}

	items := s.ranked(sp.ProductID)
	back := map[int64]bool{}
	carried := []int64{}
	var history []model.Change
	now := s.Now()
	for i := range items {
		it := &items[i]
		if it.SprintID != sp.ID || it.Status == model.StatusDone {
			continue
		}
		back[it.ID] = true
		carried = append(carried, it.ID)
		if it.Status != model.StatusReady {
			history = append(history, s.setStatus(it, model.StatusReady))
		}
		it.SprintID = 0
		it.UpdatedAt = now
	}
	if len(back) > 0 {
		items = liftToTop(items, func(it model.Item) bool { return back[it.ID] })
		if err := s.store.UpdateItems(items); err != nil {
			return model.Sprint{}, err
		}
		for _, ch := range history {
			if err := s.store.AddChange(ch); err != nil {
				return model.Sprint{}, err
			}
		}
	}
	sp.State = model.SprintClosed
	sp.CarriedOver = &carried
	if err := s.store.UpdateSprint(sp); err != nil {
		return model.Sprint{}, err
	}
	return sp, nil
}

// activeSprint returns the active sprint of a product, if it has one.
func (s *Service) activeSprint(productID int64) (model.Sprint, bool) {
	for _, sp := range s.store.Sprints(productID) {
		if sp.State == model.SprintActive {
			return sp, true
		}
	}
	return model.Sprint{}, false
}
