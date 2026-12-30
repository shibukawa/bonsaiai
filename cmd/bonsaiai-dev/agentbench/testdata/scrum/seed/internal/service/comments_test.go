package service

import (
	"testing"

	"example.com/scrum/internal/model"
)

func TestComments(t *testing.T) {
	f := newFixture(t)
	it := f.item("Cart", 3)
	first := must[model.Comment](t)(f.svc.AddComment(f.dev, it.ID, " Which payment providers? "))
	f.clock.Advance(time30m)
	second := must[model.Comment](t)(f.svc.AddComment(f.owner, it.ID, "Cards first."))
	if first.AuthorID != f.dev.ID || first.Body != "Which payment providers?" || !first.CreatedAt.Equal(start) {
		t.Fatalf("AddComment = %+v", first)
	}
	must[model.Comment](t)(f.svc.AddComment(f.master, it.ID, "Let's split it."))

	list := must[[]model.Comment](t)(f.svc.Comments(f.viewer, it.ID))
	if len(list) != 3 || list[0].ID != first.ID || list[1].ID != second.ID {
		t.Fatalf("Comments = %+v", list)
	}
	_, err := f.svc.AddComment(f.dev, it.ID, "   ")
	wantInvalid(t, err, "body")
}
