package api

import (
	"net/http"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/service"
)

type itemRequest struct {
	Title       string     `json:"title"`
	Description string     `json:"description"`
	Kind        model.Kind `json:"kind"`
	Points      int        `json:"points"`
	Labels      []string   `json:"labels"`
	AssigneeID  int64      `json:"assignee_id"`
}

type itemPatchRequest struct {
	Title         *string     `json:"title"`
	Description   *string     `json:"description"`
	Kind          *model.Kind `json:"kind"`
	Points        *int        `json:"points"`
	Labels        *[]string   `json:"labels"`
	AssigneeID    *int64      `json:"assignee_id"`
	Blocked       *bool       `json:"blocked"`
	BlockedReason *string     `json:"blocked_reason"`
}

type itemsResponse struct {
	Items  []model.Item `json:"items"`
	Total  int          `json:"total"`
	Limit  int          `json:"limit"`
	Offset int          `json:"offset"`
}

type moveRequest struct {
	Rank int `json:"rank"`
}

type statusRequest struct {
	Status model.Status `json:"status"`
}

// listItems handles GET /api/products/{id}/items?status=&label=&q=&limit=&offset=.
func (s *Server) listItems(w http.ResponseWriter, r *http.Request, actor model.User) error {
	productID, err := pathID(r, "id")
	if err != nil {
		return err
	}
	q, err := itemQuery(r)
	if err != nil {
		return err
	}
	page, err := s.svc.ListItems(actor, productID, q)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, itemsResponse{Items: page.Items, Total: page.Total, Limit: page.Limit, Offset: page.Offset})
	return nil
}

// itemQuery reads the query parameters of a list of items.
func itemQuery(r *http.Request) (service.ItemQuery, error) {
	v := r.URL.Query()
	q := service.ItemQuery{
		Status: model.Status(v.Get("status")),
		Label:  v.Get("label"),
		Q:      v.Get("q"),
	}
	switch b := v.Get("blocked"); b {
	case "":
	case "true", "false":
		blocked := b == "true"
		q.Blocked = &blocked
	default:
		return q, model.Invalid("blocked", "must be true or false, not %q", b)
	}
	var err error
	if q.Limit, err = queryInt(r, "limit"); err != nil {
		return q, err
	}
	if q.Offset, err = queryInt(r, "offset"); err != nil {
		return q, err
	}
	return q, nil
}

// createItem handles POST /api/products/{id}/items.
func (s *Server) createItem(w http.ResponseWriter, r *http.Request, actor model.User) error {
	productID, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req itemRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	it, err := s.svc.CreateItem(actor, productID, service.ItemInput{
		Title:       req.Title,
		Description: req.Description,
		Kind:        req.Kind,
		Points:      req.Points,
		Labels:      req.Labels,
		AssigneeID:  req.AssigneeID,
	})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusCreated, it)
	return nil
}

// getItem handles GET /api/items/{id}.
func (s *Server) getItem(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	it, err := s.svc.Item(actor, id)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, it)
	return nil
}

// updateItem handles PATCH /api/items/{id}.
func (s *Server) updateItem(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req itemPatchRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	it, err := s.svc.UpdateItem(actor, id, service.ItemPatch{
		Title:         req.Title,
		Description:   req.Description,
		Kind:          req.Kind,
		Points:        req.Points,
		Labels:        req.Labels,
		AssigneeID:    req.AssigneeID,
		Blocked:       req.Blocked,
		BlockedReason: req.BlockedReason,
	})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, it)
	return nil
}

// deleteItem handles DELETE /api/items/{id}: the item is removed from its backlog.
func (s *Server) deleteItem(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	if _, err := s.svc.DeleteItem(actor, id); err != nil {
		return err
	}
	noContent(w)
	return nil
}

// moveItem handles POST /api/items/{id}/move {"rank": N}.
func (s *Server) moveItem(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req moveRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	it, err := s.svc.MoveItem(actor, id, req.Rank)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, it)
	return nil
}

// changeStatus handles POST /api/items/{id}/status {"status": "..."}.
func (s *Server) changeStatus(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req statusRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	if req.Status == "" {
		return model.Invalid("status", "is required")
	}
	it, err := s.svc.ChangeStatus(actor, id, req.Status)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, it)
	return nil
}
