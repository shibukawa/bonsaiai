// Package report computes what the team looks at to plan and to follow a sprint: velocity,
// burndown and a sprint's summary. Its functions take the records they need and change
// none of them.
package report

import (
	"math"

	"example.com/scrum/internal/model"
)

// DefaultVelocityWindow is how many closed sprints the velocity is the mean of.
const DefaultVelocityWindow = 3

// inSprint returns the items planned into a sprint, leaving out those removed.
func inSprint(items []model.Item, sprintID int64) []model.Item {
	var out []model.Item
	for _, it := range items {
		if it.SprintID == sprintID && it.Status != model.StatusRemoved {
			out = append(out, it)
		}
	}
	return out
}

// DonePoints returns the points of a sprint's items that are done.
func DonePoints(items []model.Item, sprintID int64) int {
	total := 0
	for _, it := range inSprint(items, sprintID) {
		if it.Status == model.StatusDone {
			total += it.Points
		}
	}
	return total
}

// CommittedPoints returns the points of every item planned into a sprint.
func CommittedPoints(items []model.Item, sprintID int64) int {
	total := 0
	for _, it := range inSprint(items, sprintID) {
		total += it.Points
	}
	return total
}

// round2 rounds x to two decimals.
func round2(x float64) float64 { return math.Round(x*100) / 100 }
