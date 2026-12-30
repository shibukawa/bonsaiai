package model

import (
	"strings"
	"time"
)

// User is a member of the team, or a reader.
type User struct {
	ID        int64     `json:"id"`
	Name      string    `json:"name"`
	Email     string    `json:"email"`
	Role      Role      `json:"role"`
	CreatedAt time.Time `json:"created_at"`
}

// NormalizeEmail returns an address trimmed and in lower case, the form it is stored in.
func NormalizeEmail(email string) string {
	return strings.ToLower(strings.TrimSpace(email))
}

// Validate checks the user's fields.
func (u User) Validate() error {
	if err := requireText("name", u.Name, MaxNameLen); err != nil {
		return err
	}
	if err := validateEmail(u.Email); err != nil {
		return err
	}
	if !u.Role.Valid() {
		return invalid("role", "must be one of product_owner, scrum_master, developer, viewer")
	}
	return nil
}

// validateEmail does the small check worth doing on an address: one @, with text on each
// side and a dot in the domain.
func validateEmail(email string) error {
	if email == "" {
		return invalid("email", "is required")
	}
	if err := limitText("email", email, 254); err != nil {
		return err
	}
	local, domain, ok := strings.Cut(email, "@")
	if !ok || local == "" || domain == "" || strings.Contains(domain, "@") ||
		!strings.Contains(domain, ".") || strings.ContainsAny(email, " \t\r\n") {
		return invalid("email", "%q is not an email address", email)
	}
	return nil
}
