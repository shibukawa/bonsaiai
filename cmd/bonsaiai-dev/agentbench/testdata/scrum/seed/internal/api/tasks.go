package api

import (
	"net/http"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/service"
)

type tasksResponse struct {
	Tasks []model.Task `json:"tasks"`
}

type taskRequest struct {
	Title     string `json:"title"`
	Remaining int    `json:"remaining"`
}

type taskPatchRequest struct {
	Title     *string `json:"title"`
	Done      *bool   `json:"done"`
	Remaining *int    `json:"remaining"`
}

// listTasks handles GET /api/items/{id}/tasks.
func (s *Server) listTasks(w http.ResponseWriter, r *http.Request, actor model.User) error {
	itemID, err := pathID(r, "id")
	if err != nil {
		return err
	}
	tasks, err := s.svc.Tasks(actor, itemID)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, tasksResponse{Tasks: tasks})
	return nil
}

// createTask handles POST /api/items/{id}/tasks.
func (s *Server) createTask(w http.ResponseWriter, r *http.Request, actor model.User) error {
	itemID, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req taskRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	t, err := s.svc.CreateTask(actor, itemID, service.TaskInput{Title: req.Title, Remaining: req.Remaining})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusCreated, t)
	return nil
}

// updateTask handles PATCH /api/tasks/{id}.
func (s *Server) updateTask(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req taskPatchRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	t, err := s.svc.UpdateTask(actor, id, service.TaskPatch{Title: req.Title, Done: req.Done, Remaining: req.Remaining})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, t)
	return nil
}

// deleteTask handles DELETE /api/tasks/{id}.
func (s *Server) deleteTask(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	if err := s.svc.DeleteTask(actor, id); err != nil {
		return err
	}
	noContent(w)
	return nil
}
