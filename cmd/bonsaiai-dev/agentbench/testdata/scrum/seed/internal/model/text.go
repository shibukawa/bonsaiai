package model

import (
	"strings"
	"unicode/utf8"
)

// Limits on the lengths of text fields, in characters.
const (
	MaxNameLen        = 100
	MaxTitleLen       = 200
	MaxDescriptionLen = 5000
	MaxCommentLen     = 2000
	MaxLabelLen       = 32
	MaxLabels         = 10
)

// requireText checks that s, once trimmed, is between 1 and max characters long.
func requireText(field, s string, max int) error {
	s = strings.TrimSpace(s)
	if s == "" {
		return invalid(field, "is required")
	}
	return limitText(field, s, max)
}

// limitText checks that s is at most max characters long.
func limitText(field, s string, max int) error {
	if n := utf8.RuneCountInString(s); n > max {
		return invalid(field, "is %d characters long, at most %d allowed", n, max)
	}
	return nil
}
