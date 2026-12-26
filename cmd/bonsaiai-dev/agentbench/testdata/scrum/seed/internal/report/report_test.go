package report

import (
	"time"

	"example.com/scrum/internal/model"
)

var day1 = model.Date{Year: 2025, Month: time.March, Day: 3}

// sprint returns a closed sprint of ten days that ends `weeks` two-week periods after day1.
func sprint(id int64, weeks int, state model.SprintState) model.Sprint {
	start := day1.AddDays(14 * weeks)
	return model.Sprint{ID: id, ProductID: 1, Name: "Sprint", Start: start, End: start.AddDays(9),
		State: state, Capacity: 30}
}

func item(id, sprintID int64, points int, status model.Status) model.Item {
	return model.Item{ID: id, ProductID: 1, Title: "item", Kind: model.KindStory, Status: status,
		Points: points, Rank: int(id), SprintID: sprintID}
}

// at returns noon of day d of the sprint that starts on day1 (day 0 is day1).
func at(d int) time.Time {
	return day1.AddDays(d).Start().Add(12 * time.Hour)
}

func changes(itemID int64, steps ...any) []model.Change {
	var out []model.Change
	from := model.StatusNew
	for i := 0; i < len(steps); i += 2 {
		to := steps[i].(model.Status)
		out = append(out, model.Change{ItemID: itemID, From: from, To: to, At: at(steps[i+1].(int))})
		from = to
	}
	return out
}
