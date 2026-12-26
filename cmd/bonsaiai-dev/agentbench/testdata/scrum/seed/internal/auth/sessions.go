package auth

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"sync"
	"time"

	"example.com/scrum/internal/clock"
)

// DefaultTTL is how long a session lasts after it is last used.
const DefaultTTL = 12 * time.Hour

// Sessions keeps the tokens of logged-in users, in memory: a restart logs everyone out. It is
// safe for use by several goroutines.
type Sessions struct {
	clock clock.Clock
	ttl   time.Duration

	mu      sync.Mutex
	byToken map[string]session
}

type session struct {
	userID  int64
	expires time.Time
}

// NewSessions returns an empty set of sessions that last ttl (DefaultTTL if ttl is 0) after
// their last use.
func NewSessions(c clock.Clock, ttl time.Duration) *Sessions {
	if ttl <= 0 {
		ttl = DefaultTTL
	}
	return &Sessions{clock: c, ttl: ttl, byToken: map[string]session{}}
}

// Create starts a session for the user and returns its token.
func (s *Sessions) Create(userID int64) (string, error) {
	b := make([]byte, 24)
	if _, err := rand.Read(b); err != nil {
		return "", fmt.Errorf("new token: %w", err)
	}
	token := hex.EncodeToString(b)
	s.mu.Lock()
	defer s.mu.Unlock()
	s.byToken[token] = session{userID: userID, expires: s.clock.Now().Add(s.ttl)}
	return token, nil
}

// Lookup returns the user of a token, and extends its session. It reports false for a token
// it does not know or whose session has expired.
func (s *Sessions) Lookup(token string) (int64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	sess, ok := s.byToken[token]
	if !ok {
		return 0, false
	}
	now := s.clock.Now()
	if !now.Before(sess.expires) {
		delete(s.byToken, token)
		return 0, false
	}
	sess.expires = now.Add(s.ttl)
	s.byToken[token] = sess
	return sess.userID, true
}

// Revoke ends the session of a token.
func (s *Sessions) Revoke(token string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.byToken, token)
}

// Len returns the number of sessions, expired ones included until they are looked up.
func (s *Sessions) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.byToken)
}
