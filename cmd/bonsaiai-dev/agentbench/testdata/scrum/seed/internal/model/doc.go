// Package model defines the records the service keeps (users, products, backlog items,
// sprints, tasks, comments and status changes), how each is validated, and the workflow an
// item's status follows.
//
// The types here know nothing about storage or permissions; the service package combines
// them with those.
package model
