package report

import (
	"cmp"
	"slices"

	"example.com/scrum/internal/model"
)

// SummaryItem is an item as a sprint's summary shows it.
type SummaryItem struct {
	ID        int64        `json:"id"`
	Title     string       `json:"title"`
	Kind      model.Kind   `json:"kind"`
	Status    model.Status `json:"status"`
	Points    int          `json:"points"`
	TasksOpen int          `json:"tasks_open"`
	HoursLeft int          `json:"hours_left"`
}

// Summary is where a sprint stands, or how it ended.
type Summary struct {
	SprintID   int64             `json:"sprint_id"`
	Name       string            `json:"name"`
	Goal       string            `json:"goal"`
	State      model.SprintState `json:"state"`
	Start      model.Date        `json:"start"`
	End        model.Date        `json:"end"`
	Capacity   int               `json:"capacity"`
	Committed  int               `json:"committed"`
	Completed  int               `json:"completed"`
	ItemsTotal int               `json:"items_total"`
	ItemsDone  int               `json:"items_done"`
	HoursLeft  int               `json:"hours_left"`
	// Percent is the share of the committed points that is done, 0 to 100.
	Percent int `json:"percent"`
	// Items are the sprint's items in backlog order.
	Items []SummaryItem `json:"items"`
	// CarriedOver are the items that went back to the backlog when the sprint closed.
	CarriedOver []int64 `json:"carried_over"`
}

// Summarize returns the summary of a sprint, given the items of its product and the tasks
// of those items (by item ID).
func Summarize(sp model.Sprint, items []model.Item, tasks map[int64][]model.Task) Summary {
	planned := inSprint(items, sp.ID)
	slices.SortFunc(planned, func(a, b model.Item) int {
		return cmp.Or(cmp.Compare(a.Rank, b.Rank), cmp.Compare(a.ID, b.ID))
	})
	s := Summary{
		SprintID:    sp.ID,
		Name:        sp.Name,
		Goal:        sp.Goal,
		State:       sp.State,
		Start:       sp.Start,
		End:         sp.End,
		Capacity:    sp.Capacity,
		Committed:   CommittedPoints(items, sp.ID),
		Completed:   DonePoints(items, sp.ID),
		ItemsTotal:  len(planned),
		Items:       make([]SummaryItem, 0, len(planned)),
		CarriedOver: []int64{},
	}
	if sp.CarriedOver != nil {
		s.CarriedOver = append(s.CarriedOver, *sp.CarriedOver...)
	}
	for _, it := range planned {
		si := SummaryItem{ID: it.ID, Title: it.Title, Kind: it.Kind, Status: it.Status, Points: it.Points}
		for _, t := range tasks[it.ID] {
			if !t.Done {
				si.TasksOpen++
				si.HoursLeft += t.Remaining
			}
		}
		if it.Status == model.StatusDone {
			s.ItemsDone++
		}
		s.HoursLeft += si.HoursLeft
		s.Items = append(s.Items, si)
	}
	if s.Committed > 0 {
		s.Percent = s.Completed * 100 / s.Committed
	}
	return s
}
