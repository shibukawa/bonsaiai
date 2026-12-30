package auth

import (
	"context"
	"testing"
	"time"

	"example.com/scrum/internal/clock"
	"example.com/scrum/internal/model"
)

func TestSessions(t *testing.T) {
	c := clock.NewFake(time.Date(2025, 3, 3, 9, 0, 0, 0, time.UTC))
	s := NewSessions(c, time.Hour)
	token, err := s.Create(7)
	if err != nil {
		t.Fatal(err)
	}
	if len(token) != 48 {
		t.Fatalf("token %q is %d characters, want 48", token, len(token))
	}
	other, _ := s.Create(7)
	if other == token {
		t.Fatal("two sessions got the same token")
	}

	c.Advance(50 * time.Minute)
	if id, ok := s.Lookup(token); !ok || id != 7 {
		t.Fatalf("Lookup = %d, %v; want 7, true", id, ok)
	}
	c.Advance(50 * time.Minute) // within an hour of the last use
	if _, ok := s.Lookup(token); !ok {
		t.Fatal("a session used 50 minutes ago expired")
	}
	c.Advance(time.Hour)
	if _, ok := s.Lookup(token); ok {
		t.Fatal("a session unused for an hour is still valid")
	}
	if _, ok := s.Lookup("nope"); ok {
		t.Fatal("an unknown token is valid")
	}
	s.Revoke(other)
	if s.Len() != 0 {
		t.Fatalf("Len() = %d after expiry and revocation, want 0", s.Len())
	}
}

func TestBearerToken(t *testing.T) {
	tests := map[string]string{
		"Bearer abc":   "abc",
		"bearer  abc ": "abc",
		"Basic abc":    "",
		"abc":          "",
		"":             "",
	}
	for header, want := range tests {
		if got := BearerToken(header); got != want {
			t.Errorf("BearerToken(%q) = %q, want %q", header, got, want)
		}
	}
}

func TestUserInContext(t *testing.T) {
	if _, ok := UserFrom(context.Background()); ok {
		t.Fatal("an empty context has a user")
	}
	u := model.User{ID: 3, Name: "Ana"}
	got, ok := UserFrom(WithUser(context.Background(), u))
	if !ok || got != u {
		t.Fatalf("UserFrom = %+v, %v", got, ok)
	}
}
