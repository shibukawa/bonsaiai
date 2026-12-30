package service

import (
	"errors"
	"testing"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/store"
)

func TestEnsureOwner(t *testing.T) {
	f := newFixture(t)
	u, added, err := f.svc.EnsureOwner("Someone Else", "else@example.com")
	if err != nil || added || u.ID != f.owner.ID {
		t.Fatalf("EnsureOwner on a store with users = %+v, %v, %v", u, added, err)
	}
	if f.owner.Role != model.RoleProductOwner {
		t.Fatalf("the first user is a %s", f.owner.Role)
	}
}

func TestLogin(t *testing.T) {
	f := newFixture(t)
	u, err := f.svc.Login(" DANA@example.com")
	if err != nil || u.ID != f.dev.ID {
		t.Fatalf("Login = %+v, %v", u, err)
	}
	if _, err := f.svc.Login("nobody@example.com"); !errors.Is(err, ErrUnknownUser) {
		t.Fatalf("Login of a stranger: err = %v, want ErrUnknownUser", err)
	}
}

func TestCreateUser(t *testing.T) {
	f := newFixture(t)
	_, err := f.svc.CreateUser(f.owner, UserInput{Name: "Dup", Email: "Dana@example.com", Role: model.RoleDeveloper})
	if !errors.Is(err, store.ErrDuplicate) {
		t.Fatalf("a second user with Dana's address: err = %v", err)
	}
	_, err = f.svc.CreateUser(f.owner, UserInput{Name: "Bad", Email: "bad@example.com", Role: "boss"})
	wantInvalid(t, err, "role")
	_, err = f.svc.CreateUser(f.master, UserInput{Name: "New", Email: "new@example.com", Role: model.RoleDeveloper})
	wantForbidden(t, err)

	users := must[[]model.User](t)(f.svc.Users(f.viewer))
	if len(users) != 4 {
		t.Fatalf("%d users, want 4", len(users))
	}
}
