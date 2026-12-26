package api

import (
	"net/http"

	"example.com/scrum/internal/model"
)

type commentsResponse struct {
	Comments []model.Comment `json:"comments"`
}

type commentRequest struct {
	Body string `json:"body"`
}

// listComments handles GET /api/items/{id}/comments.
func (s *Server) listComments(w http.ResponseWriter, r *http.Request, actor model.User) error {
	itemID, err := pathID(r, "id")
	if err != nil {
		return err
	}
	comments, err := s.svc.Comments(actor, itemID)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, commentsResponse{Comments: comments})
	return nil
}

// createComment handles POST /api/items/{id}/comments.
func (s *Server) createComment(w http.ResponseWriter, r *http.Request, actor model.User) error {
	itemID, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req commentRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	c, err := s.svc.AddComment(actor, itemID, req.Body)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusCreated, c)
	return nil
}
