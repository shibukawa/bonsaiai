package scrum

import (
	"fmt"
	"strings"
)

// Item is a product backlog item.
type Item struct {
	ID          int    `json:"id"`
	Title       string `json:"title"`
	Description string `json:"description"`
	Kind        string `json:"kind"`
	Status      string `json:"status"`
	Points      int    `json:"points"`
	Rank        int    `json:"rank"`
	SprintID    int    `json:"sprint_id"`
}

var (
	kinds    = map[string]bool{"story": true, "bug": true, "chore": true}
	statuses = map[string]bool{"new": true, "ready": true, "in_progress": true, "done": true}
	points   = map[int]bool{0: true, 1: true, 2: true, 3: true, 5: true, 8: true, 13: true, 21: true}

	// transitions are the status changes allowed.
	transitions = map[string]bool{
		"new>ready":         true,
		"ready>in_progress": true,
		"in_progress>done":  true,
		"done>in_progress":  true,
	}
)

func checkTitle(t string) error {
	if strings.TrimSpace(t) == "" {
		return invalid("title is required")
	}
	return nil
}

func checkKind(k string) error {
	if !kinds[k] {
		return invalid(fmt.Sprintf("kind %q: must be story, bug or chore", k))
	}
	return nil
}

func checkPoints(p int) error {
	if !points[p] {
		return invalid("points must be 0, 1, 2, 3, 5, 8, 13 or 21")
	}
	return nil
}

// checkStatus checks the change of it to the status to; active is the id of the active sprint
// (0: none).
func checkStatus(it *Item, to string, active int) error {
	if !statuses[to] {
		return invalid(fmt.Sprintf("status %q is unknown", to))
	}
	if !transitions[it.Status+">"+to] {
		return conflict(fmt.Sprintf("%s cannot become %s", it.Status, to))
	}
	if to == "ready" && it.Kind == "story" && it.Points == 0 {
		return conflict("a story must be estimated before it is ready")
	}
	if to == "in_progress" && (active == 0 || it.SprintID != active) {
		return conflict("the item is not in the active sprint")
	}
	return nil
}
