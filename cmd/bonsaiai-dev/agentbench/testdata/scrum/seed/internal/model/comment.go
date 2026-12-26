package model

import "time"

// Comment is a note a user left on an item.
type Comment struct {
	ID        int64     `json:"id"`
	ItemID    int64     `json:"item_id"`
	AuthorID  int64     `json:"author_id"`
	Body      string    `json:"body"`
	CreatedAt time.Time `json:"created_at"`
}

// Validate checks the comment's fields.
func (c Comment) Validate() error {
	return requireText("body", c.Body, MaxCommentLen)
}
