package service

import (
	"errors"
	"strings"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/store"
)

// UserInput is what a new user is made of.
type UserInput struct {
	Name  string
	Email string
	Role  model.Role
}

// Login returns the user with the email address, or ErrUnknownUser.
func (s *Service) Login(email string) (model.User, error) {
	u, err := s.store.UserByEmail(email)
	if errors.Is(err, store.ErrNotFound) {
		return model.User{}, ErrUnknownUser
	}
	return u, err
}

// User returns the user with the ID. It is what the API uses to find who a session is of.
func (s *Service) User(id int64) (model.User, error) {
	return s.store.User(id)
}

// Users returns every user.
func (s *Service) Users(actor model.User) ([]model.User, error) {
	if err := allow(actor, auth.Read); err != nil {
		return nil, err
	}
	return s.store.Users(), nil
}

// CreateUser adds a user. Two users may not share an email address.
func (s *Service) CreateUser(actor model.User, in UserInput) (model.User, error) {
	if err := allow(actor, auth.ManageUsers); err != nil {
		return model.User{}, err
	}
	return s.createUser(in)
}

// EnsureOwner makes sure the service has a user to start with: if it has none, it adds a
// product owner with the name and address given. It reports whether it added one.
func (s *Service) EnsureOwner(name, email string) (model.User, bool, error) {
	if users := s.store.Users(); len(users) > 0 {
		return users[0], false, nil
	}
	u, err := s.createUser(UserInput{Name: name, Email: email, Role: model.RoleProductOwner})
	return u, err == nil, err
}

func (s *Service) createUser(in UserInput) (model.User, error) {
	u := model.User{
		Name:      strings.TrimSpace(in.Name),
		Email:     model.NormalizeEmail(in.Email),
		Role:      in.Role,
		CreatedAt: s.Now(),
	}
	if err := u.Validate(); err != nil {
		return model.User{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.store.CreateUser(u)
}
