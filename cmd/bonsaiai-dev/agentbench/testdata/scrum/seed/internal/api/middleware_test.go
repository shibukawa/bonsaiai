package api

import (
	"bytes"
	"errors"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/service"
	"example.com/scrum/internal/store"
)

func TestRecoverPanics(t *testing.T) {
	var logs bytes.Buffer
	s := &Server{log: slog.New(slog.NewTextHandler(&logs, nil))}
	h := s.recoverPanics(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		panic("boom")
	}))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/api/me", nil))
	wantError(t, rec, http.StatusInternalServerError, codeInternal)
	if !strings.Contains(logs.String(), "boom") {
		t.Fatalf("the panic was not logged: %s", logs.String())
	}
}

func TestLogRequests(t *testing.T) {
	var logs bytes.Buffer
	s := &Server{log: slog.New(slog.NewTextHandler(&logs, nil))}
	h := s.logRequests(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTeapot)
	}))
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("GET", "/api/tea", nil))
	if line := logs.String(); !strings.Contains(line, "status=418") || !strings.Contains(line, "path=/api/tea") {
		t.Fatalf("log line %q", line)
	}
}

func TestUnknownRoute(t *testing.T) {
	ts := newTestServer(t)
	wantError(t, ts.as(viewer, "GET", "/api/nothing", nil), http.StatusNotFound, codeNotFound)
	wantError(t, ts.as(viewer, "PUT", "/api/products", nil), http.StatusNotFound, codeNotFound)
}

func TestPage(t *testing.T) {
	ts := newTestServer(t)
	for path, want := range map[string]string{
		"/":          "<title>",
		"/app.js":    "function",
		"/style.css": "body",
	} {
		rec := ts.do("", "GET", path, nil)
		wantStatus(t, rec, http.StatusOK)
		if !strings.Contains(rec.Body.String(), want) {
			t.Errorf("%s does not hold %q", path, want)
		}
	}
}

func TestDescribe(t *testing.T) {
	tests := []struct {
		err    error
		status int
		code   string
	}{
		{badRequest("x"), http.StatusBadRequest, codeBadRequest},
		{errUnauthorized, http.StatusUnauthorized, codeUnauthorized},
		{service.ErrUnknownUser, http.StatusUnauthorized, codeUnauthorized},
		{auth.Require(model.User{Role: model.RoleViewer}, auth.ManageItems), http.StatusForbidden, codeForbidden},
		{store.ErrNotFound, http.StatusNotFound, codeNotFound},
		{store.ErrDuplicate, http.StatusConflict, codeConflict},
		{&service.ConflictError{Message: "no"}, http.StatusConflict, codeConflict},
		{model.Invalid("title", "is required"), http.StatusUnprocessableEntity, codeInvalid},
		{errors.New("disk full"), http.StatusInternalServerError, codeInternal},
	}
	for _, tt := range tests {
		status, body := describe(tt.err)
		if status != tt.status || body.Error.Code != tt.code {
			t.Errorf("describe(%v) = %d %s, want %d %s", tt.err, status, body.Error.Code, tt.status, tt.code)
		}
	}
	if _, body := describe(errors.New("disk full")); body.Error.Message != "internal error" {
		t.Errorf("an internal error shows its message %q", body.Error.Message)
	}
}
