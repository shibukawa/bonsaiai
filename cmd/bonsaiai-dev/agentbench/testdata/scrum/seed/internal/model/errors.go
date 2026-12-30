package model

import "fmt"

// ValidationError reports a field whose value is not acceptable.
type ValidationError struct {
	Field   string
	Message string
}

func (e *ValidationError) Error() string {
	return e.Field + ": " + e.Message
}

// invalid returns a *ValidationError for field.
func invalid(field, format string, args ...any) error {
	return &ValidationError{Field: field, Message: fmt.Sprintf(format, args...)}
}

// Invalid returns a *ValidationError for field, for checks made outside this package.
func Invalid(field, format string, args ...any) error {
	return invalid(field, format, args...)
}
