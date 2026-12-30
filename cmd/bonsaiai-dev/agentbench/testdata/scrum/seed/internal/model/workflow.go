package model

import "time"

// Status is where an item is in its workflow.
type Status string

// The statuses of an item.
const (
	StatusNew        Status = "new"
	StatusReady      Status = "ready"
	StatusInProgress Status = "in_progress"
	StatusDone       Status = "done"
	StatusRemoved    Status = "removed"
)

// Statuses lists every status, in workflow order.
var Statuses = []Status{StatusNew, StatusReady, StatusInProgress, StatusDone, StatusRemoved}

// Valid reports whether s is one of Statuses.
func (s Status) Valid() bool {
	for _, known := range Statuses {
		if s == known {
			return true
		}
	}
	return false
}

// Open reports whether work remains on an item in status s: it is neither done nor removed.
func (s Status) Open() bool {
	return s == StatusNew || s == StatusReady || s == StatusInProgress
}

// transitions lists the moves the workflow allows, besides removal, which any status but
// removed itself may make.
var transitions = map[Status][]Status{
	StatusNew:        {StatusReady},
	StatusReady:      {StatusInProgress},
	StatusInProgress: {StatusDone},
	StatusDone:       {StatusInProgress},
}

// CanTransition reports whether the workflow lets an item go from one status to another. It
// says nothing of the conditions of a move (an estimate, a sprint, a role), which the
// service checks.
func CanTransition(from, to Status) bool {
	if from == StatusRemoved || !from.Valid() || !to.Valid() {
		return false
	}
	if to == StatusRemoved {
		return true
	}
	for _, next := range transitions[from] {
		if next == to {
			return true
		}
	}
	return false
}

// Change is one move of an item's status. An item's changes, in order, are its history.
type Change struct {
	ItemID int64     `json:"item_id"`
	From   Status    `json:"from"`
	To     Status    `json:"to"`
	At     time.Time `json:"at"`
}
