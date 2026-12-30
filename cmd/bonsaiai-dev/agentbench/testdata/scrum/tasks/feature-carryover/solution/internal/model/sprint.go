package model

// SprintState is where a sprint is in its life.
type SprintState string

// The states of a sprint.
const (
	SprintPlanned SprintState = "planned"
	SprintActive  SprintState = "active"
	SprintClosed  SprintState = "closed"
)

// MaxSprintDays is the longest a sprint may last.
const MaxSprintDays = 31

// Sprint is a time box in which the team works on a set of a product's items.
type Sprint struct {
	ID        int64       `json:"id"`
	ProductID int64       `json:"product_id"`
	Name      string      `json:"name"`
	Goal      string      `json:"goal"`
	Start     Date        `json:"start"`
	End       Date        `json:"end"`
	State     SprintState `json:"state"`
	Capacity  int         `json:"capacity"`
	// CarriedOver are the IDs of the items that went back to the backlog when the sprint
	// closed, in the order they had; nil until then. (A pointer keeps a Sprint comparable.)
	CarriedOver *[]int64 `json:"carried_over,omitempty"`
}

// Validate checks the fields a user sets.
func (s Sprint) Validate() error {
	if err := requireText("name", s.Name, MaxNameLen); err != nil {
		return err
	}
	if err := limitText("goal", s.Goal, MaxDescriptionLen); err != nil {
		return err
	}
	if s.Start.IsZero() {
		return invalid("start", "is required")
	}
	if s.End.IsZero() {
		return invalid("end", "is required")
	}
	if s.End.Before(s.Start) {
		return invalid("end", "is before the start")
	}
	if n := s.Start.DaysUntil(s.End) + 1; n > MaxSprintDays {
		return invalid("end", "the sprint lasts %d days, at most %d allowed", n, MaxSprintDays)
	}
	if s.Capacity <= 0 {
		return invalid("capacity", "must be a positive number of points")
	}
	switch s.State {
	case SprintPlanned, SprintActive, SprintClosed:
	default:
		return invalid("state", "unknown state %q", s.State)
	}
	return nil
}

// Days returns every day of the sprint, from its start to its end.
func (s Sprint) Days() []Date {
	if s.Start.IsZero() || s.End.Before(s.Start) {
		return nil
	}
	days := make([]Date, 0, s.Start.DaysUntil(s.End)+1)
	for d := s.Start; !d.After(s.End); d = d.AddDays(1) {
		days = append(days, d)
	}
	return days
}

// Open reports whether items may still be planned into the sprint.
func (s Sprint) Open() bool { return s.State == SprintPlanned || s.State == SprintActive }
