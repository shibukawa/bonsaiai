package service

import (
	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/report"
)

// MaxVelocityWindow is the most sprints a velocity may be the mean of.
const MaxVelocityWindow = 20

// Velocity returns the velocity of a product over its last n closed sprints
// (report.DefaultVelocityWindow if n is 0).
func (s *Service) Velocity(actor model.User, productID int64, n int) (report.Velocity, error) {
	if err := allow(actor, auth.Read); err != nil {
		return report.Velocity{}, err
	}
	if n == 0 {
		n = report.DefaultVelocityWindow
	}
	if n < 1 || n > MaxVelocityWindow {
		return report.Velocity{}, model.Invalid("sprints", "must be between 1 and %d", MaxVelocityWindow)
	}
	if _, err := s.store.Product(productID); err != nil {
		return report.Velocity{}, err
	}
	return report.ComputeVelocity(s.store.Sprints(productID), s.store.Items(productID), n), nil
}

// Burndown returns the burndown of a sprint up to today.
func (s *Service) Burndown(actor model.User, sprintID int64) (report.Burndown, error) {
	if err := allow(actor, auth.Read); err != nil {
		return report.Burndown{}, err
	}
	sp, err := s.store.Sprint(sprintID)
	if err != nil {
		return report.Burndown{}, err
	}
	items := s.itemsOf(sp)
	history := make(map[int64][]model.Change, len(items))
	for _, it := range items {
		history[it.ID] = s.store.Changes(it.ID)
	}
	return report.ComputeBurndown(sp, items, history, s.Today()), nil
}

// Summary returns the summary of a sprint.
func (s *Service) Summary(actor model.User, sprintID int64) (report.Summary, error) {
	if err := allow(actor, auth.Read); err != nil {
		return report.Summary{}, err
	}
	sp, err := s.store.Sprint(sprintID)
	if err != nil {
		return report.Summary{}, err
	}
	items := s.itemsOf(sp)
	tasks := make(map[int64][]model.Task, len(items))
	for _, it := range items {
		tasks[it.ID] = s.store.Tasks(it.ID)
	}
	return report.Summarize(sp, items, tasks), nil
}
