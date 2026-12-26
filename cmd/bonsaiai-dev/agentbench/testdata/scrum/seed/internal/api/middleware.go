package api

import (
	"fmt"
	"net/http"
	"runtime/debug"
	"strings"
	"time"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
)

// apiFunc is a handler that returns its error for the server to write.
type apiFunc func(w http.ResponseWriter, r *http.Request) error

// userFunc is a handler of an authenticated request; actor is who it comes from.
type userFunc func(w http.ResponseWriter, r *http.Request, actor model.User) error

// public serves a handler that needs no login.
func (s *Server) public(h apiFunc) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := h(w, r); err != nil {
			s.writeError(w, r, err)
		}
	})
}

// authed serves a handler to logged-in users alone: it finds the user of the request's
// token, answering 401 if there is none, and puts the user in the request's context.
func (s *Server) authed(h userFunc) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		u, err := s.authenticate(r)
		if err != nil {
			s.writeError(w, r, err)
			return
		}
		r = r.WithContext(auth.WithUser(r.Context(), u))
		if err := h(w, r, u); err != nil {
			s.writeError(w, r, err)
		}
	})
}

// authenticate returns the user of a request's bearer token.
func (s *Server) authenticate(r *http.Request) (model.User, error) {
	token := auth.BearerToken(r.Header.Get("Authorization"))
	if token == "" {
		return model.User{}, errUnauthorized
	}
	id, ok := s.sessions.Lookup(token)
	if !ok {
		return model.User{}, errUnauthorized
	}
	u, err := s.svc.User(id)
	if err != nil {
		// The user is gone since the session began.
		s.sessions.Revoke(token)
		return model.User{}, errUnauthorized
	}
	return u, nil
}

// statusRecorder remembers the status a handler wrote.
type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (rec *statusRecorder) WriteHeader(status int) {
	if rec.status == 0 {
		rec.status = status
	}
	rec.ResponseWriter.WriteHeader(status)
}

func (rec *statusRecorder) Write(b []byte) (int, error) {
	if rec.status == 0 {
		rec.status = http.StatusOK
	}
	return rec.ResponseWriter.Write(b)
}

// code returns the status written, 200 if the handler wrote nothing.
func (rec *statusRecorder) code() int {
	if rec.status == 0 {
		return http.StatusOK
	}
	return rec.status
}

// recorder returns w as a *statusRecorder, wrapping it if it is not one yet.
func recorder(w http.ResponseWriter) *statusRecorder {
	if rec, ok := w.(*statusRecorder); ok {
		return rec
	}
	return &statusRecorder{ResponseWriter: w}
}

// logRequests logs each request with its status and how long it took.
func (s *Server) logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		began := time.Now()
		rec := recorder(w)
		next.ServeHTTP(rec, r)
		s.log.Info("request", "method", r.Method, "path", r.URL.Path,
			"status", rec.code(), "duration", time.Since(began).Round(time.Microsecond))
	})
}

// recoverPanics turns a panic of a handler into a 500 response.
func (s *Server) recoverPanics(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := recorder(w)
		defer func() {
			v := recover()
			if v == nil {
				return
			}
			if v == http.ErrAbortHandler {
				panic(v)
			}
			s.log.Error("panic", "method", r.Method, "path", r.URL.Path,
				"panic", fmt.Sprint(v), "stack", string(debug.Stack()))
			if rec.status == 0 {
				writeJSON(rec, http.StatusInternalServerError,
					errorBody{errorDetail{Code: codeInternal, Message: "internal error"}})
			}
		}()
		next.ServeHTTP(rec, r)
	})
}

// notifyChanges calls the server's OnChange after each API request that succeeded and may
// have changed something.
func (s *Server) notifyChanges(next http.Handler) http.Handler {
	if s.onChange == nil {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := recorder(w)
		next.ServeHTTP(rec, r)
		if r.Method != http.MethodGet && r.Method != http.MethodHead &&
			strings.HasPrefix(r.URL.Path, "/api/") && r.URL.Path != "/api/login" && rec.code() < 400 {
			s.onChange()
		}
	})
}
