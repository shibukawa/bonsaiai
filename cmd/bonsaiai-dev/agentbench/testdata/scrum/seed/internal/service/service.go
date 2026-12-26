// Package service holds the rules of the backlog: who may do what, how items are ranked,
// estimated and planned, and how sprints start and close. The API calls it with the user a
// request comes from; it keeps its records in a store.Store.
package service

import (
	"sync"
	"time"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/clock"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/store"
)

// Service applies the rules of the backlog to a store.
type Service struct {
	store store.Store
	clock clock.Clock

	// mu serialises the changes: most of them read several records and then write them, and
	// ranking touches every item of a product.
	mu sync.Mutex
}

// New returns a service that keeps its records in st and reads the time from c (the
// system's clock if c is nil).
func New(st store.Store, c clock.Clock) *Service {
	if c == nil {
		c = clock.System{}
	}
	return &Service{store: st, clock: c}
}

// Now returns the service's time, in UTC.
func (s *Service) Now() time.Time { return s.clock.Now().UTC() }

// Today returns the day it is, by the service's clock.
func (s *Service) Today() model.Date { return model.DateOf(s.Now()) }

// allow returns nil if actor may do the action, or an error that wraps auth.ErrForbidden.
func allow(actor model.User, action auth.Action) error {
	return auth.Require(actor, action)
}
