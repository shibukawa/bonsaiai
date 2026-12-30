package scrum

import (
	"net/http"
	"strconv"
	"sync"
)

type service struct {
	mu sync.Mutex
	b  *backlog
	sprints
}

// NewHandler returns a new, empty backlog service.
func NewHandler() http.Handler {
	s := &service{b: newBacklog(), sprints: newSprints()}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/items", s.handle(s.create))
	mux.HandleFunc("GET /api/items", s.handle(s.list))
	mux.HandleFunc("GET /api/items/{id}", s.handle(s.get))
	mux.HandleFunc("PATCH /api/items/{id}", s.handle(s.patch))
	mux.HandleFunc("DELETE /api/items/{id}", s.handle(s.delete))
	mux.HandleFunc("POST /api/items/{id}/move", s.handle(s.move))
	mux.HandleFunc("POST /api/items/{id}/status", s.handle(s.status))
	mux.HandleFunc("POST /api/sprints", s.handle(s.createSprint))
	mux.HandleFunc("GET /api/sprints", s.handle(s.listSprints))
	mux.HandleFunc("GET /api/sprints/{id}", s.handle(s.getSprint))
	mux.HandleFunc("POST /api/sprints/{id}/items", s.handle(s.addItem))
	mux.HandleFunc("DELETE /api/sprints/{id}/items/{item}", s.handle(s.removeItem))
	mux.HandleFunc("POST /api/sprints/{id}/start", s.handle(s.start))
	mux.HandleFunc("POST /api/sprints/{id}/close", s.handle(s.close))
	mux.HandleFunc("GET /api/velocity", s.handle(s.velocity))
	return mux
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
		Title       string `json:"title"`
		Description string `json:"description"`
		Kind        string `json:"kind"`
		Points      int    `json:"points"`
	}
	if err := decode(r, &in); err != nil {
		return 0, nil, err
	}
	if in.Kind == "" {
		in.Kind = "story"
	}
	for _, err := range []error{checkTitle(in.Title), checkKind(in.Kind), checkPoints(in.Points)} {
		if err != nil {
			return 0, nil, err
		}
	}
	it := &Item{Title: in.Title, Description: in.Description, Kind: in.Kind, Status: "new", Points: in.Points}
	s.b.add(it)
	return http.StatusCreated, it, nil
}

func (s *service) list(r *http.Request) (int, any, error) {
	st := r.URL.Query().Get("status")
	if st != "" && !statuses[st] {
		return 0, nil, invalid("unknown status " + st)
	}
	return http.StatusOK, s.b.list(st), nil
}

func (s *service) get(r *http.Request) (int, any, error) {
	it, err := s.item(r)
	if err != nil {
		return 0, nil, err
	}
	return http.StatusOK, it, nil
}

func (s *service) patch(r *http.Request) (int, any, error) {
	it, err := s.item(r)
	if err != nil {
		return 0, nil, err
	}
	var in struct {
		Title       *string `json:"title"`
		Description *string `json:"description"`
		Kind        *string `json:"kind"`
		Points      *int    `json:"points"`
	}
	if err := decode(r, &in); err != nil {
		return 0, nil, err
	}
	next := *it
	if in.Title != nil {
		next.Title = *in.Title
	}
	if in.Description != nil {
		next.Description = *in.Description
	}
	if in.Kind != nil {
		next.Kind = *in.Kind
	}
	if in.Points != nil {
		next.Points = *in.Points
	}
	for _, err := range []error{checkTitle(next.Title), checkKind(next.Kind), checkPoints(next.Points)} {
		if err != nil {
			return 0, nil, err
		}
	}
	*it = next
	return http.StatusOK, it, nil
}

func (s *service) delete(r *http.Request) (int, any, error) {
	it, err := s.item(r)
	if err != nil {
		return 0, nil, err
	}
	if sp := s.byID[it.SprintID]; sp != nil {
		sp.drop(it.ID)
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

func (s *service) status(r *http.Request) (int, any, error) {
	it, err := s.item(r)
	if err != nil {
		return 0, nil, err
	}
	var in struct {
		Status string `json:"status"`
	}
	if err := decode(r, &in); err != nil {
		return 0, nil, err
	}
	if err := checkStatus(it, in.Status, s.active()); err != nil {
		return 0, nil, err
	}
	it.Status = in.Status
	return http.StatusOK, it, nil
}
