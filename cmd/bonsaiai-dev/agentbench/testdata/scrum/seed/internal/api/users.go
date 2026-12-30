package api

import (
	"net/http"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/service"
)

type loginRequest struct {
	Email string `json:"email"`
}

type loginResponse struct {
	Token string     `json:"token"`
	User  model.User `json:"user"`
}

// login handles POST /api/login: it starts a session for the user with the address.
func (s *Server) login(w http.ResponseWriter, r *http.Request) error {
	var req loginRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	if req.Email == "" {
		return model.Invalid("email", "is required")
	}
	u, err := s.svc.Login(req.Email)
	if err != nil {
		return err
	}
	token, err := s.sessions.Create(u.ID)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, loginResponse{Token: token, User: u})
	return nil
}

// me handles GET /api/me: the user logged in.
func (s *Server) me(w http.ResponseWriter, r *http.Request, actor model.User) error {
	writeJSON(w, http.StatusOK, actor)
	return nil
}

type usersResponse struct {
	Users []model.User `json:"users"`
}

// listUsers handles GET /api/users.
func (s *Server) listUsers(w http.ResponseWriter, r *http.Request, actor model.User) error {
	users, err := s.svc.Users(actor)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, usersResponse{Users: users})
	return nil
}

type userRequest struct {
	Name  string     `json:"name"`
	Email string     `json:"email"`
	Role  model.Role `json:"role"`
}

// createUser handles POST /api/users.
func (s *Server) createUser(w http.ResponseWriter, r *http.Request, actor model.User) error {
	var req userRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	u, err := s.svc.CreateUser(actor, service.UserInput{Name: req.Name, Email: req.Email, Role: req.Role})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusCreated, u)
	return nil
}
