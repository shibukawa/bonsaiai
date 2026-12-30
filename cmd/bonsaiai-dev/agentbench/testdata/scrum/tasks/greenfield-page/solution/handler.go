package scrum

import (
	"embed"
	"net/http"
	"strconv"
	"sync"
)

//go:embed web
var web embed.FS

type service struct {
	mu sync.Mutex
	b  *backlog
}

// NewHandler returns a new, empty backlog service with its page.
func NewHandler() http.Handler {
	s := &service{b: newBacklog()}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/items", s.handle(s.create))
	mux.HandleFunc("GET /api/items", s.handle(s.list))
	mux.HandleFunc("DELETE /api/items/{id}", s.handle(s.delete))
	mux.HandleFunc("POST /api/items/{id}/move", s.handle(s.move))
	mux.HandleFunc("GET /{$}", file("web/index.html", "text/html; charset=utf-8"))
	mux.HandleFunc("GET /app.js", file("web/app.js", "text/javascript; charset=utf-8"))
	mux.HandleFunc("GET /style.css", file("web/style.css", "text/css; charset=utf-8"))
	return mux
}

// file serves the embedded file name.
func file(name, ctype string) http.HandlerFunc {
	b, err := web.ReadFile(name)
	if err != nil {
		panic(err)
	}
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", ctype)
		w.Write(b)
	}
}

// handle runs f with the lock held and writes its result: status and body, or the error.
func (s *service) handle(f func(*http.Request) (int, any, error)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		s.mu.Lock()
		defer s.mu.Unlock()
		status, body, err := f(r)
		switch {
		case err != nil:
			writeError(w, err)
		case body == nil:
			w.WriteHeader(status)
		default:
			writeJSON(w, status, body)
		}
	}
}

func (s *service) item(r *http.Request) (*Item, error) {
	id, err := strconv.Atoi(r.PathValue("id"))
	if err != nil {
		return nil, notFound("no such item")
	}
	return s.b.get(id)
}

func (s *service) create(r *http.Request) (int, any, error) {
	var in struct {
		Title  string `json:"title"`
		Kind   string `json:"kind"`
		Points int    `json:"points"`
	}
	if err := decode(r, &in); err != nil {
		return 0, nil, err
	}
	if in.Kind == "" {
		in.Kind = "story"
	}
	it := &Item{Title: in.Title, Kind: in.Kind, Points: in.Points}
	if err := check(it); err != nil {
		return 0, nil, err
	}
	s.b.add(it)
	return http.StatusCreated, it, nil
}

func (s *service) list(r *http.Request) (int, any, error) {
	return http.StatusOK, s.b.list(), nil
}

func (s *service) delete(r *http.Request) (int, any, error) {
	it, err := s.item(r)
	if err != nil {
		return 0, nil, err
	}
	s.b.remove(it.ID)
	return http.StatusNoContent, nil, nil
}

func (s *service) move(r *http.Request) (int, any, error) {
	it, err := s.item(r)
	if err != nil {
		return 0, nil, err
	}
	var in struct {
		Rank int `json:"rank"`
	}
	if err := decode(r, &in); err != nil {
		return 0, nil, err
	}
	if err := s.b.move(it.ID, in.Rank); err != nil {
		return 0, nil, err
	}
	return http.StatusOK, it, nil
}
