package model

import "testing"

func TestCanTransition(t *testing.T) {
	tests := []struct {
		from, to Status
		want     bool
	}{
		{StatusNew, StatusReady, true},
		{StatusReady, StatusInProgress, true},
		{StatusInProgress, StatusDone, true},
		{StatusDone, StatusInProgress, true},
		{StatusNew, StatusRemoved, true},
		{StatusDone, StatusRemoved, true},
		{StatusNew, StatusInProgress, false},
		{StatusNew, StatusDone, false},
		{StatusReady, StatusNew, false},
		{StatusInProgress, StatusReady, false},
		{StatusDone, StatusReady, false},
		{StatusRemoved, StatusNew, false},
		{StatusRemoved, StatusRemoved, false},
		{StatusNew, StatusNew, false},
		{StatusNew, "doing", false},
	}
	for _, tt := range tests {
		if got := CanTransition(tt.from, tt.to); got != tt.want {
			t.Errorf("CanTransition(%s, %s) = %v, want %v", tt.from, tt.to, got, tt.want)
		}
	}
}

func TestStatusOpen(t *testing.T) {
	open := map[Status]bool{StatusNew: true, StatusReady: true, StatusInProgress: true}
	for _, s := range Statuses {
		if got := s.Open(); got != open[s] {
			t.Errorf("%s.Open() = %v, want %v", s, got, open[s])
		}
	}
}
