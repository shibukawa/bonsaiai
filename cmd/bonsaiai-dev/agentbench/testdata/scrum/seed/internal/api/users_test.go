package api

import (
	"net/http"
	"testing"
	"time"

	"example.com/scrum/internal/model"
)

func TestLogin(t *testing.T) {
	ts := newTestServer(t)
	rec := ts.do("", "POST", "/api/login", `{"email": "DANA@example.com"}`)
	wantStatus(t, rec, http.StatusOK)
	resp := decodeAs[loginResponse](t, rec)
	if resp.Token == "" || resp.User.Role != model.RoleDeveloper {
		t.Fatalf("login = %+v", resp)
	}

	rec = ts.do(resp.Token, "GET", "/api/me", nil)
	wantStatus(t, rec, http.StatusOK)
	if me := decodeAs[model.User](t, rec); me.Email != "dana@example.com" {
		t.Fatalf("me = %+v", me)
	}
	if ts.changes != 0 {
		t.Fatalf("logging in counted as %d changes", ts.changes)
	}
}

func TestLoginErrors(t *testing.T) {
	ts := newTestServer(t)
	tests := []struct {
		body   string
		status int
		code   string
	}{
		{`{"email": "nobody@example.com"}`, http.StatusUnauthorized, codeUnauthorized},
		{`{"email": ""}`, http.StatusUnprocessableEntity, codeInvalid},
		{`{"email": 42}`, http.StatusUnprocessableEntity, codeInvalid},
		{`{"email": "dana@example.com"`, http.StatusBadRequest, codeBadRequest},
		{`{"email": "dana@example.com", "password": "x"}`, http.StatusBadRequest, codeBadRequest},
		{`{"email": "dana@example.com"} {}`, http.StatusBadRequest, codeBadRequest},
		{``, http.StatusBadRequest, codeBadRequest},
	}
	for _, tt := range tests {
		t.Run(tt.body, func(t *testing.T) {
			wantError(t, ts.do("", "POST", "/api/login", tt.body), tt.status, tt.code)
		})
	}
}

func TestUnauthenticated(t *testing.T) {
	ts := newTestServer(t)
	wantError(t, ts.do("", "GET", "/api/me", nil), http.StatusUnauthorized, codeUnauthorized)
	wantError(t, ts.do("not-a-token", "GET", "/api/products", nil), http.StatusUnauthorized, codeUnauthorized)

	ts.clock.Advance(sessionTTL + time.Hour)
	wantError(t, ts.as(owner, "GET", "/api/me", nil), http.StatusUnauthorized, codeUnauthorized)
}

func TestUsers(t *testing.T) {
	ts := newTestServer(t)
	rec := ts.as(viewer, "GET", "/api/users", nil)
	wantStatus(t, rec, http.StatusOK)
	if users := decodeAs[usersResponse](t, rec).Users; len(users) != 4 {
		t.Fatalf("%d users, want 4", len(users))
	}

	newUser := map[string]any{"name": "Nia New", "email": "nia@example.com", "role": "developer"}
	rec = ts.as(owner, "POST", "/api/users", newUser)
	wantStatus(t, rec, http.StatusCreated)
	if u := decodeAs[model.User](t, rec); u.ID == 0 || u.Role != model.RoleDeveloper {
		t.Fatalf("created %+v", u)
	}
	wantError(t, ts.as(owner, "POST", "/api/users", newUser), http.StatusConflict, codeConflict)
	wantError(t, ts.as(master, "POST", "/api/users", newUser), http.StatusForbidden, codeForbidden)
	e := wantError(t, ts.as(owner, "POST", "/api/users", map[string]any{"name": "X", "email": "x@example.com", "role": "admin"}),
		http.StatusUnprocessableEntity, codeInvalid)
	if e.Field != "role" {
		t.Fatalf("field %q, want role", e.Field)
	}
}
