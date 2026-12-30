package model

import (
	"errors"
	"testing"
	"time"
)

func validSprint() Sprint {
	return Sprint{
		Name:     "Sprint 1",
		Start:    Date{2025, time.March, 3},
		End:      Date{2025, time.March, 14},
		State:    SprintPlanned,
		Capacity: 20,
	}
}

func TestSprintValidate(t *testing.T) {
	tests := []struct {
		name   string
		change func(*Sprint)
		field  string
	}{
		{"valid", func(*Sprint) {}, ""},
		{"one day", func(s *Sprint) { s.End = s.Start }, ""},
		{"no name", func(s *Sprint) { s.Name = "" }, "name"},
		{"no start", func(s *Sprint) { s.Start = Date{} }, "start"},
		{"no end", func(s *Sprint) { s.End = Date{} }, "end"},
		{"end before start", func(s *Sprint) { s.End = s.Start.AddDays(-1) }, "end"},
		{"too long", func(s *Sprint) { s.End = s.Start.AddDays(MaxSprintDays) }, "end"},
		{"no capacity", func(s *Sprint) { s.Capacity = 0 }, "capacity"},
		{"bad state", func(s *Sprint) { s.State = "done" }, "state"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := validSprint()
			tt.change(&s)
			err := s.Validate()
			if tt.field == "" {
				if err != nil {
					t.Fatalf("Validate() = %v", err)
				}
				return
			}
			var ve *ValidationError
			if !errors.As(err, &ve) || ve.Field != tt.field {
				t.Fatalf("Validate() = %v, want a validation error of %q", err, tt.field)
			}
		})
	}
}

func TestSprintDays(t *testing.T) {
	s := validSprint()
	days := s.Days()
	if len(days) != 12 {
		t.Fatalf("len(Days()) = %d, want 12", len(days))
	}
	if days[0] != s.Start || days[len(days)-1] != s.End {
		t.Fatalf("Days() runs from %v to %v, want %v to %v", days[0], days[len(days)-1], s.Start, s.End)
	}
}

func TestTaskAndCommentValidate(t *testing.T) {
	if err := (Task{Title: "Write the handler", Remaining: 4}).Validate(); err != nil {
		t.Errorf("valid task: %v", err)
	}
	if err := (Task{Title: "x", Remaining: -1}).Validate(); err == nil {
		t.Error("negative hours were accepted")
	}
	if err := (Task{Title: "x", Done: true, Remaining: 2}).Validate(); err == nil {
		t.Error("a done task with hours left was accepted")
	}
	if err := (Comment{Body: " "}).Validate(); err == nil {
		t.Error("an empty comment was accepted")
	}
}
