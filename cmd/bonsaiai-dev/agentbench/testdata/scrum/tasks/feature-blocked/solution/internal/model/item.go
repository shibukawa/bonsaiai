package model

import (
	"slices"
	"strings"
	"time"
)

// Kind is what sort of work an item is.
type Kind string

// The kinds of backlog item.
const (
	KindStory Kind = "story"
	KindBug   Kind = "bug"
	KindChore Kind = "chore"
)

// Kinds lists every kind of item.
var Kinds = []Kind{KindStory, KindBug, KindChore}

// Valid reports whether k is one of Kinds.
func (k Kind) Valid() bool { return slices.Contains(Kinds, k) }

// PointScale is the estimates an item may have, besides 0 for "not estimated".
var PointScale = []int{1, 2, 3, 5, 8, 13, 21}

// ValidPoints reports whether p is 0 or on the PointScale.
func ValidPoints(p int) bool { return p == 0 || slices.Contains(PointScale, p) }

// Item is an entry of a product's backlog.
type Item struct {
	ID          int64    `json:"id"`
	ProductID   int64    `json:"product_id"`
	Title       string   `json:"title"`
	Description string   `json:"description"`
	Kind        Kind     `json:"kind"`
	Status      Status   `json:"status"`
	Points      int      `json:"points"`
	Rank        int      `json:"rank"`
	SprintID    int64    `json:"sprint_id"`
	AssigneeID  int64    `json:"assignee_id"`
	Labels      []string `json:"labels"`
	// Blocked is set while something outside the team holds the item up; BlockedReason says
	// what.
	Blocked       bool      `json:"blocked"`
	BlockedReason string    `json:"blocked_reason"`
	CreatedAt     time.Time `json:"created_at"`
	UpdatedAt     time.Time `json:"updated_at"`
}

// Estimated reports whether the item has points.
func (it Item) Estimated() bool { return it.Points > 0 }

// Ranked reports whether the item has a place in the backlog: every item has one but those
// removed.
func (it Item) Ranked() bool { return it.Status != StatusRemoved }

// HasLabel reports whether the item carries label (compared as NormalizeLabels writes it).
func (it Item) HasLabel(label string) bool {
	return slices.Contains(it.Labels, strings.ToLower(strings.TrimSpace(label)))
}

// Validate checks the fields a user sets. It does not check the status against the workflow,
// nor the rank or the sprint, which the service keeps.
func (it Item) Validate() error {
	if err := requireText("title", it.Title, MaxTitleLen); err != nil {
		return err
	}
	if err := limitText("description", it.Description, MaxDescriptionLen); err != nil {
		return err
	}
	if err := limitText("blocked_reason", it.BlockedReason, MaxTitleLen); err != nil {
		return err
	}
	if !it.Kind.Valid() {
		return invalid("kind", "must be one of story, bug, chore")
	}
	if !it.Status.Valid() {
		return invalid("status", "unknown status %q", it.Status)
	}
	if !ValidPoints(it.Points) {
		return invalid("points", "must be 0 or one of 1, 2, 3, 5, 8, 13, 21")
	}
	if it.AssigneeID < 0 {
		return invalid("assignee_id", "must not be negative")
	}
	_, err := NormalizeLabels(it.Labels)
	return err
}

// NormalizeLabels returns labels trimmed, in lower case, without duplicates and sorted. A
// label is made of letters, digits, '-' and '_'. The result is never nil.
func NormalizeLabels(labels []string) ([]string, error) {
	out := make([]string, 0, len(labels))
	for _, l := range labels {
		l = strings.ToLower(strings.TrimSpace(l))
		if l == "" {
			return nil, invalid("labels", "a label must not be empty")
		}
		if len(l) > MaxLabelLen {
			return nil, invalid("labels", "label %q is longer than %d characters", l, MaxLabelLen)
		}
		for _, r := range l {
			if !isLabelRune(r) {
				return nil, invalid("labels", "label %q may hold only letters, digits, '-' and '_'", l)
			}
		}
		if !slices.Contains(out, l) {
			out = append(out, l)
		}
	}
	if len(out) > MaxLabels {
		return nil, invalid("labels", "at most %d labels allowed", MaxLabels)
	}
	slices.Sort(out)
	return out, nil
}

func isLabelRune(r rune) bool {
	return r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '-' || r == '_'
}
