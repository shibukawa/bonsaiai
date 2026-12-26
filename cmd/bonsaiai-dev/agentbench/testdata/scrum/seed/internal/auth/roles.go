// Package auth knows who a request comes from (sessions and their tokens) and what each role
// may do.
package auth

import (
	"errors"
	"fmt"

	"example.com/scrum/internal/model"
)

// Action is something a user may or may not be allowed to do.
type Action string

// The actions the service checks.
const (
	Read          Action = "read"           // see products, backlogs, sprints and reports
	ChangeStatus  Action = "change_status"  // move an item along the workflow
	ManageTasks   Action = "manage_tasks"   // add, change and delete an item's tasks
	Comment       Action = "comment"        // comment on an item
	ManageSprints Action = "manage_sprints" // create, change, start and close sprints, plan them
	ManageItems   Action = "manage_items"   // create and change items, estimate and assign them
	RankItems     Action = "rank_items"     // move an item in the backlog
	RemoveItems   Action = "remove_items"   // take an item out of the backlog
	ManageProduct Action = "manage_product" // create, change and delete products
	ManageUsers   Action = "manage_users"   // add users
)

// grants lists what each role may do. Each role may do what the one below it may.
var grants = map[model.Role][]Action{
	model.RoleViewer:       {Read},
	model.RoleDeveloper:    {Read, ChangeStatus, ManageTasks, Comment},
	model.RoleScrumMaster:  {Read, ChangeStatus, ManageTasks, Comment, ManageSprints},
	model.RoleProductOwner: {Read, ChangeStatus, ManageTasks, Comment, ManageSprints, ManageItems, RankItems, RemoveItems, ManageProduct, ManageUsers},
}

// Can reports whether a user with the role may do the action.
func Can(role model.Role, action Action) bool {
	for _, a := range grants[role] {
		if a == action {
			return true
		}
	}
	return false
}

// ErrForbidden is returned (wrapped) when a user may not do what they asked.
var ErrForbidden = errors.New("forbidden")

// Require returns nil if the user may do the action, or an error that wraps ErrForbidden.
func Require(u model.User, action Action) error {
	if Can(u.Role, action) {
		return nil
	}
	return fmt.Errorf("a %s may not %s: %w", roleName(u.Role), describe(action), ErrForbidden)
}

func roleName(r model.Role) string {
	switch r {
	case model.RoleProductOwner:
		return "product owner"
	case model.RoleScrumMaster:
		return "scrum master"
	case model.RoleDeveloper:
		return "developer"
	case model.RoleViewer:
		return "viewer"
	}
	return "user without a role"
}

func describe(a Action) string {
	switch a {
	case Read:
		return "read the backlog"
	case ChangeStatus:
		return "change an item's status"
	case ManageTasks:
		return "change tasks"
	case Comment:
		return "comment"
	case ManageSprints:
		return "manage sprints"
	case ManageItems:
		return "change items"
	case RankItems:
		return "rank items"
	case RemoveItems:
		return "remove items"
	case ManageProduct:
		return "manage products"
	case ManageUsers:
		return "add users"
	}
	return string(a)
}
