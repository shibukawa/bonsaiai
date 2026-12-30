package model

// MaxRemaining is the most hours a task may have left.
const MaxRemaining = 1000

// Task is a piece of the work on an item, with the hours that remain of it.
type Task struct {
	ID        int64  `json:"id"`
	ItemID    int64  `json:"item_id"`
	Title     string `json:"title"`
	Done      bool   `json:"done"`
	Remaining int    `json:"remaining"`
}

// Validate checks the task's fields.
func (t Task) Validate() error {
	if err := requireText("title", t.Title, MaxTitleLen); err != nil {
		return err
	}
	if t.Remaining < 0 || t.Remaining > MaxRemaining {
		return invalid("remaining", "must be between 0 and %d hours", MaxRemaining)
	}
	if t.Done && t.Remaining != 0 {
		return invalid("remaining", "a done task has no hours left")
	}
	return nil
}
