package model

// Role is what a user does in the team, which decides what they may change.
type Role string

// The roles of a Scrum team, and a reader from outside it.
const (
	RoleProductOwner Role = "product_owner"
	RoleScrumMaster  Role = "scrum_master"
	RoleDeveloper    Role = "developer"
	RoleViewer       Role = "viewer"
)

// Roles lists every role, the most powerful first.
var Roles = []Role{RoleProductOwner, RoleScrumMaster, RoleDeveloper, RoleViewer}

// Valid reports whether r is one of Roles.
func (r Role) Valid() bool {
	for _, known := range Roles {
		if r == known {
			return true
		}
	}
	return false
}
