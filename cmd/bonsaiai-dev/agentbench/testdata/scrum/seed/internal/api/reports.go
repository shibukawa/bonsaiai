package api

import (
	"net/http"

	"example.com/scrum/internal/model"
)

// burndown handles GET /api/sprints/{id}/burndown.
func (s *Server) burndown(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	b, err := s.svc.Burndown(actor, id)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, b)
	return nil
}

// summary handles GET /api/sprints/{id}/summary.
func (s *Server) summary(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	sum, err := s.svc.Summary(actor, id)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, sum)
	return nil
}

// velocity handles GET /api/products/{id}/velocity?sprints=N.
func (s *Server) velocity(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	n, err := queryInt(r, "sprints")
	if err != nil {
		return err
	}
	v, err := s.svc.Velocity(actor, id, n)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, v)
	return nil
}
