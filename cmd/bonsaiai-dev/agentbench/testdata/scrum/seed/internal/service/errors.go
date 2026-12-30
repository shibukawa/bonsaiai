package service

import (
	"errors"
	"fmt"
)

// ConflictError reports a request the rules of the backlog do not allow in the present state
// of things: a move the workflow forbids, a sprint over its capacity, a second active sprint.
type ConflictError struct {
	Message string
}

func (e *ConflictError) Error() string { return e.Message }

// conflict returns a *ConflictError.
func conflict(format string, args ...any) error {
	return &ConflictError{Message: fmt.Sprintf(format, args...)}
}

// IsConflict reports whether err is or wraps a *ConflictError.
func IsConflict(err error) bool {
	var ce *ConflictError
	return errors.As(err, &ce)
}

// ErrUnknownUser is returned by Login for an address no user has.
var ErrUnknownUser = errors.New("no user has this email address")
