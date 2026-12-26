package auth

import (
	"errors"
	"testing"

	"example.com/scrum/internal/model"
)

func TestCan(t *testing.T) {
	all := []Action{Read, ChangeStatus, ManageTasks, Comment, ManageSprints, ManageItems, RankItems, RemoveItems, ManageProduct, ManageUsers}
	allowed := map[model.Role]int{ // how many of all, from the start, the role may do
		model.RoleViewer:       1,
		model.RoleDeveloper:    4,
		model.RoleScrumMaster:  5,
		model.RoleProductOwner: len(all),
	}
	for role, n := range allowed {
		for i, a := range all {
			if got, want := Can(role, a), i < n; got != want {
				t.Errorf("Can(%s, %s) = %v, want %v", role, a, got, want)
			}
		}
	}
	if Can("", Read) {
		t.Error("a user without a role may read")
	}
}

func TestRequire(t *testing.T) {
	dev := model.User{Name: "Dev", Role: model.RoleDeveloper}
	if err := Require(dev, ChangeStatus); err != nil {
		t.Fatalf("Require(developer, change_status) = %v", err)
	}
	err := Require(dev, RankItems)
	if !errors.Is(err, ErrForbidden) {
		t.Fatalf("Require(developer, rank_items) = %v, want ErrForbidden", err)
	}
	if want := "a developer may not rank items: forbidden"; err.Error() != want {
		t.Fatalf("message = %q, want %q", err, want)
	}
}
