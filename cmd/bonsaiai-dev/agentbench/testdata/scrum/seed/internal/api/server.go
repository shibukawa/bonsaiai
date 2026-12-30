// Package api is the service's HTTP interface: JSON in and out under /api, and the page at /.
//
// A client logs in with POST /api/login and sends the token it gets back as
// "Authorization: Bearer TOKEN". Errors come as {"error": {"code": ..., "message": ...}}.
package api

import (
	"io"
	"log/slog"
	"net/http"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/service"
	"example.com/scrum/web"
)

// Config is what a Server is made of.
type Config struct {
	Service  *service.Service
	Sessions *auth.Sessions
	// Logger logs each request and each internal error; nil discards them.
	Logger *slog.Logger
	// OnChange, if not nil, is called after each API request that may have changed
	// something (any method but GET and HEAD) and succeeded.
	OnChange func()
}

// Server serves the API and the page.
type Server struct {
	svc      *service.Service
	sessions *auth.Sessions
	log      *slog.Logger
	onChange func()
	handler  http.Handler
}

// New returns a server.
func New(cfg Config) *Server {
	s := &Server{
		svc:      cfg.Service,
		sessions: cfg.Sessions,
		log:      cfg.Logger,
		onChange: cfg.OnChange,
	}
	if s.log == nil {
		s.log = slog.New(slog.NewTextHandler(io.Discard, nil))
	}
	mux := http.NewServeMux()
	s.routes(mux)
	mux.Handle("/", web.Handler())
	s.handler = s.recoverPanics(s.logRequests(s.notifyChanges(mux)))
	return s
}

// ServeHTTP serves a request.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.handler.ServeHTTP(w, r)
}
