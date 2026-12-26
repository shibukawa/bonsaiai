package service

import (
	"errors"
	"testing"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/store"
)

func TestProducts(t *testing.T) {
	f := newFixture(t)
	_, err := f.svc.CreateProduct(f.owner, ProductInput{Name: "  "})
	wantInvalid(t, err, "name")
	_, err = f.svc.CreateProduct(f.master, ProductInput{Name: "Blog"})
	wantForbidden(t, err)

	blog := must[model.Product](t)(f.svc.CreateProduct(f.owner, ProductInput{Name: " Blog ", Description: "Posts"}))
	if blog.Name != "Blog" || !blog.CreatedAt.Equal(start) {
		t.Fatalf("CreateProduct = %+v", blog)
	}
	name := "Weblog"
	got := must[model.Product](t)(f.svc.UpdateProduct(f.owner, blog.ID, ProductPatch{Name: &name}))
	if got.Name != "Weblog" || got.Description != "Posts" {
		t.Fatalf("UpdateProduct = %+v", got)
	}
	list := must[[]model.Product](t)(f.svc.Products(f.viewer))
	if len(list) != 2 {
		t.Fatalf("%d products, want 2", len(list))
	}
	if err := f.svc.DeleteProduct(f.owner, blog.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := f.svc.Product(f.viewer, blog.ID); !errors.Is(err, store.ErrNotFound) {
		t.Fatalf("a deleted product: err = %v", err)
	}
}

func TestDeleteProductWithActiveSprint(t *testing.T) {
	f := newFixture(t)
	sp := f.sprint("S1", 10)
	must[model.Sprint](t)(f.svc.StartSprint(f.master, sp.ID))
	wantConflict(t, f.svc.DeleteProduct(f.owner, f.product.ID))
	must[model.Sprint](t)(f.svc.CloseSprint(f.master, sp.ID))
	if err := f.svc.DeleteProduct(f.owner, f.product.ID); err != nil {
		t.Fatal(err)
	}
}
