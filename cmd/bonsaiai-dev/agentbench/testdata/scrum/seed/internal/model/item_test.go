package model

import (
	"errors"
	"slices"
	"strings"
	"testing"
)

func validItem() Item {
	return Item{Title: "Log in with email", Kind: KindStory, Status: StatusNew, Labels: []string{}}
}

func TestItemValidate(t *testing.T) {
	tests := []struct {
		name   string
		change func(*Item)
		field  string // "" when valid
	}{
		{"valid", func(*Item) {}, ""},
		{"estimated", func(it *Item) { it.Points = 13 }, ""},
		{"no title", func(it *Item) { it.Title = "  " }, "title"},
		{"long title", func(it *Item) { it.Title = strings.Repeat("x", MaxTitleLen+1) }, "title"},
		{"bad kind", func(it *Item) { it.Kind = "epic" }, "kind"},
		{"bad status", func(it *Item) { it.Status = "doing" }, "status"},
		{"off the scale", func(it *Item) { it.Points = 4 }, "points"},
		{"negative points", func(it *Item) { it.Points = -1 }, "points"},
		{"bad label", func(it *Item) { it.Labels = []string{"needs review"} }, "labels"},
		{"negative assignee", func(it *Item) { it.AssigneeID = -2 }, "assignee_id"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			it := validItem()
			tt.change(&it)
			err := it.Validate()
			if tt.field == "" {
				if err != nil {
					t.Fatalf("Validate() = %v, want nil", err)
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

func TestValidPoints(t *testing.T) {
	for p := -1; p <= 22; p++ {
		want := p == 0 || slices.Contains([]int{1, 2, 3, 5, 8, 13, 21}, p)
		if got := ValidPoints(p); got != want {
			t.Errorf("ValidPoints(%d) = %v, want %v", p, got, want)
		}
	}
}

func TestNormalizeLabels(t *testing.T) {
	got, err := NormalizeLabels([]string{" UI ", "backend", "ui", "api-v2"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"api-v2", "backend", "ui"}; !slices.Equal(got, want) {
		t.Fatalf("NormalizeLabels = %q, want %q", got, want)
	}
	if got, err := NormalizeLabels(nil); err != nil || got == nil || len(got) != 0 {
		t.Fatalf("NormalizeLabels(nil) = %#v, %v; want an empty slice", got, err)
	}
	many := make([]string, MaxLabels+1)
	for i := range many {
		many[i] = strings.Repeat("a", i+1)
	}
	if _, err := NormalizeLabels(many); err == nil {
		t.Fatal("too many labels were accepted")
	}
	if _, err := NormalizeLabels([]string{""}); err == nil {
		t.Fatal("an empty label was accepted")
	}
}

func TestItemHasLabel(t *testing.T) {
	it := Item{Labels: []string{"backend", "ui"}}
	if !it.HasLabel(" UI") || it.HasLabel("api") {
		t.Fatalf("HasLabel gave the wrong answer for %q", it.Labels)
	}
}
