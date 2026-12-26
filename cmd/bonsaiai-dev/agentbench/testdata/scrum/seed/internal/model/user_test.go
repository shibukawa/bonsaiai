package model

import (
	"errors"
	"testing"
)

func TestUserValidate(t *testing.T) {
	tests := []struct {
		user  User
		field string
	}{
		{User{Name: "Ana", Email: "ana@example.com", Role: RoleDeveloper}, ""},
		{User{Name: "", Email: "ana@example.com", Role: RoleDeveloper}, "name"},
		{User{Name: "Ana", Email: "", Role: RoleDeveloper}, "email"},
		{User{Name: "Ana", Email: "ana.example.com", Role: RoleDeveloper}, "email"},
		{User{Name: "Ana", Email: "ana@localhost", Role: RoleDeveloper}, "email"},
		{User{Name: "Ana", Email: "a b@example.com", Role: RoleDeveloper}, "email"},
		{User{Name: "Ana", Email: "ana@example.com", Role: "admin"}, "role"},
	}
	for _, tt := range tests {
		err := tt.user.Validate()
		if tt.field == "" {
			if err != nil {
				t.Errorf("Validate(%+v) = %v", tt.user, err)
			}
			continue
		}
		var ve *ValidationError
		if !errors.As(err, &ve) || ve.Field != tt.field {
			t.Errorf("Validate(%+v) = %v, want an error of %q", tt.user, err, tt.field)
		}
	}
}

func TestNormalizeEmail(t *testing.T) {
	if got := NormalizeEmail("  Ana@Example.COM "); got != "ana@example.com" {
		t.Fatalf("NormalizeEmail = %q", got)
	}
}

func TestRoleValid(t *testing.T) {
	for _, r := range Roles {
		if !r.Valid() {
			t.Errorf("%s is not valid", r)
		}
	}
	if Role("admin").Valid() {
		t.Error("admin is valid")
	}
}
