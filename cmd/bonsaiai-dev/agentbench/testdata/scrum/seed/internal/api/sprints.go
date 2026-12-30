package api

import (
	"net/http"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/report"
	"example.com/scrum/internal/service"
)

type sprintsResponse struct {
	Sprints []model.Sprint `json:"sprints"`
}

// sprintView is a sprint with the items planned into it.
type sprintView struct {
	model.Sprint
	Committed int          `json:"committed"`
	Items     []model.Item `json:"items"`
}

type sprintRequest struct {
	Name     string `json:"name"`
	Goal     string `json:"goal"`
	Start    string `json:"start"`
	End      string `json:"end"`
	Capacity int    `json:"capacity"`
}

type sprintPatchRequest struct {
	Name     *string `json:"name"`
	Goal     *string `json:"goal"`
	Start    *string `json:"start"`
	End      *string `json:"end"`
	Capacity *int    `json:"capacity"`
}

type sprintItemRequest struct {
	ItemID int64 `json:"item_id"`
}

// listSprints handles GET /api/products/{id}/sprints.
func (s *Server) listSprints(w http.ResponseWriter, r *http.Request, actor model.User) error {
	productID, err := pathID(r, "id")
	if err != nil {
		return err
	}
	sprints, err := s.svc.Sprints(actor, productID)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, sprintsResponse{Sprints: sprints})
	return nil
}

// createSprint handles POST /api/products/{id}/sprints.
func (s *Server) createSprint(w http.ResponseWriter, r *http.Request, actor model.User) error {
	productID, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req sprintRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	in := service.SprintInput{Name: req.Name, Goal: req.Goal, Capacity: req.Capacity}
	if in.Start, err = parseDate("start", req.Start); err != nil {
		return err
	}
	if in.End, err = parseDate("end", req.End); err != nil {
		return err
	}
	sp, err := s.svc.CreateSprint(actor, productID, in)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusCreated, sp)
	return nil
}

// getSprint handles GET /api/sprints/{id}: the sprint and its items.
func (s *Server) getSprint(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	sp, err := s.svc.Sprint(actor, id)
	if err != nil {
		return err
	}
	return s.writeSprint(w, actor, sp)
}

// writeSprint writes a sprint with its items.
func (s *Server) writeSprint(w http.ResponseWriter, actor model.User, sp model.Sprint) error {
	items, err := s.svc.SprintItems(actor, sp.ID)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, sprintView{Sprint: sp, Committed: report.CommittedPoints(items, sp.ID), Items: items})
	return nil
}

// updateSprint handles PATCH /api/sprints/{id}.
func (s *Server) updateSprint(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req sprintPatchRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	patch := service.SprintPatch{Name: req.Name, Goal: req.Goal, Capacity: req.Capacity}
	if req.Start != nil {
		d, err := parseDate("start", *req.Start)
		if err != nil {
			return err
		}
		patch.Start = &d
	}
	if req.End != nil {
		d, err := parseDate("end", *req.End)
		if err != nil {
			return err
		}
		patch.End = &d
	}
	sp, err := s.svc.UpdateSprint(actor, id, patch)
	if err != nil {
		return err
	}
	return s.writeSprint(w, actor, sp)
}

// addSprintItem handles POST /api/sprints/{id}/items {"item_id": N}.
func (s *Server) addSprintItem(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req sprintItemRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	if req.ItemID <= 0 {
		return model.Invalid("item_id", "is required")
	}
	it, err := s.svc.AddToSprint(actor, id, req.ItemID)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, it)
	return nil
}

// removeSprintItem handles DELETE /api/sprints/{id}/items/{item}.
func (s *Server) removeSprintItem(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	itemID, err := pathID(r, "item")
	if err != nil {
		return err
	}
	if _, err := s.svc.RemoveFromSprint(actor, id, itemID); err != nil {
		return err
	}
	noContent(w)
	return nil
}

// startSprint handles POST /api/sprints/{id}/start.
func (s *Server) startSprint(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	sp, err := s.svc.StartSprint(actor, id)
	if err != nil {
		return err
	}
	return s.writeSprint(w, actor, sp)
}

// closeSprint handles POST /api/sprints/{id}/close.
func (s *Server) closeSprint(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	sp, err := s.svc.CloseSprint(actor, id)
	if err != nil {
		return err
	}
	return s.writeSprint(w, actor, sp)
}
