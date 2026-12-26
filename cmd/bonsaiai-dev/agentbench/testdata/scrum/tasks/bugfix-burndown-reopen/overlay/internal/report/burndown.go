package report

import (
	"time"

	"example.com/scrum/internal/model"
)

// BurndownDay is one day of a burndown chart.
type BurndownDay struct {
	Date model.Date `json:"date"`
	// Remaining is the points not done at the end of the day; nil for a day still to come.
	Remaining *int `json:"remaining"`
	// Ideal is where the line would be if the work went down evenly to 0 on the last day.
	Ideal float64 `json:"ideal"`
}

// Burndown is the work left in a sprint, day by day.
type Burndown struct {
	SprintID int64         `json:"sprint_id"`
	Total    int           `json:"total"`
	Days     []BurndownDay `json:"days"`
}

// ComputeBurndown returns the burndown of a sprint: for each of its days, the points of its
// items not yet done at the end of that day. Whether an item was done is read from its
// history of status changes (by item ID). Days after today have no remaining points.
func ComputeBurndown(sp model.Sprint, items []model.Item, history map[int64][]model.Change, today model.Date) Burndown {
	planned := inSprint(items, sp.ID)
	b := Burndown{SprintID: sp.ID, Total: CommittedPoints(items, sp.ID)}
	days := sp.Days()
	b.Days = make([]BurndownDay, 0, len(days))
	for i, day := range days {
		bd := BurndownDay{Date: day, Ideal: ideal(b.Total, i, len(days))}
		if !day.After(today) {
			left := 0
			for _, it := range planned {
				if !DoneBy(history[it.ID], day.End()) {
					left += it.Points
				}
			}
			bd.Remaining = &left
		}
		b.Days = append(b.Days, bd)
	}
	return b
}

// DoneBy reports whether an item whose history is changes was done just before t: whether
// the last change before t took it to done.
func DoneBy(changes []model.Change, t time.Time) bool {
	done := false
	for _, c := range changes {
		if !c.At.Before(t) {
			break
		}
		if c.To == model.StatusDone {
			done = true
		}
	}
	return done
}

// ideal returns the points of the ideal line on day i of n.
func ideal(total, i, n int) float64 {
	if n <= 1 {
		return 0
	}
	return round2(float64(total) * float64(n-1-i) / float64(n-1))
}
