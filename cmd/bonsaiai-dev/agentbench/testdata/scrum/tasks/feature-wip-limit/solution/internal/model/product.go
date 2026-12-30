package model

import "time"

// Product is what a backlog is kept for.
type Product struct {
	ID          int64  `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description"`
	// WIPLimit is the most items of the product that may be in progress at once; 0 for no
	// limit.
	WIPLimit  int       `json:"wip_limit"`
	CreatedAt time.Time `json:"created_at"`
}

// Validate checks the product's fields.
func (p Product) Validate() error {
	if err := requireText("name", p.Name, MaxNameLen); err != nil {
		return err
	}
	if err := limitText("description", p.Description, MaxDescriptionLen); err != nil {
		return err
	}
	if p.WIPLimit < 0 {
		return invalid("wip_limit", "must not be negative (0 for no limit)")
	}
	return nil
}
