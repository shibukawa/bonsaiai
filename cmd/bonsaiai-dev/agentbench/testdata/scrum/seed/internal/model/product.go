package model

import "time"

// Product is what a backlog is kept for.
type Product struct {
	ID          int64     `json:"id"`
	Name        string    `json:"name"`
	Description string    `json:"description"`
	CreatedAt   time.Time `json:"created_at"`
}

// Validate checks the product's fields.
func (p Product) Validate() error {
	if err := requireText("name", p.Name, MaxNameLen); err != nil {
		return err
	}
	return limitText("description", p.Description, MaxDescriptionLen)
}
