package report

import (
	"cmp"
	"slices"

	"example.com/scrum/internal/model"
)

// SprintPoints is what one closed sprint got done.
type SprintPoints struct {
	SprintID int64      `json:"sprint_id"`
	Name     string     `json:"name"`
	End      model.Date `json:"end"`
	Points   int        `json:"points"`
}

// Velocity is the mean of the points done in a product's last closed sprints.
type Velocity struct {
	// Window is the number of sprints asked for.
	Window int `json:"window"`
	// Sprints are those the mean is taken over, the most recent first.
	Sprints []SprintPoints `json:"sprints"`
	// Mean is the velocity: points per sprint, 0 when no sprint is closed.
	Mean float64 `json:"velocity"`
}

// ComputeVelocity returns the velocity of the last n closed sprints of a product, given its
// sprints and its items. Sprints are ordered by their end date; only closed ones count, and
// when fewer than n are closed the mean is over those there are.
func ComputeVelocity(sprints []model.Sprint, items []model.Item, n int) Velocity {
	if n <= 0 {
		n = DefaultVelocityWindow
	}
	var closed []model.Sprint
	for _, s := range sprints {
		if s.State == model.SprintClosed {
			closed = append(closed, s)
		}
	}
	slices.SortFunc(closed, func(a, b model.Sprint) int {
		if c := b.End.Start().Compare(a.End.Start()); c != 0 {
			return c
		}
		return cmp.Compare(b.ID, a.ID)
	})
	if len(closed) > n {
		closed = closed[:n]
	}

	v := Velocity{Window: n, Sprints: make([]SprintPoints, 0, len(closed))}
	total := 0
	for _, s := range closed {
		p := DonePoints(items, s.ID)
		total += p
		v.Sprints = append(v.Sprints, SprintPoints{SprintID: s.ID, Name: s.Name, End: s.End, Points: p})
	}
	if len(closed) > 0 {
		v.Mean = round2(float64(total) / float64(len(closed)))
	}
	return v
}
