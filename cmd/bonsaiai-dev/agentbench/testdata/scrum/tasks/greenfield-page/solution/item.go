package scrum

import "strings"

// Item is a product backlog item.
type Item struct {
	ID     int    `json:"id"`
	Title  string `json:"title"`
	Kind   string `json:"kind"`
	Points int    `json:"points"`
	Rank   int    `json:"rank"`
}

var (
	kinds  = map[string]bool{"story": true, "bug": true, "chore": true}
	points = map[int]bool{0: true, 1: true, 2: true, 3: true, 5: true, 8: true, 13: true, 21: true}
)

// check checks the fields of a new item.
func check(it *Item) error {
	switch {
	case strings.TrimSpace(it.Title) == "":
		return invalid("title is required")
	case !kinds[it.Kind]:
		return invalid("kind must be story, bug or chore")
	case !points[it.Points]:
		return invalid("points must be 0, 1, 2, 3, 5, 8, 13 or 21")
	}
	return nil
}
