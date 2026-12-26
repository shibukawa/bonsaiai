package service

import (
	"strings"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
)

// ProductInput is what a new product is made of.
type ProductInput struct {
	Name        string
	Description string
	WIPLimit    int
}

// ProductPatch is a change to a product: the fields that are not nil.
type ProductPatch struct {
	Name        *string
	Description *string
	WIPLimit    *int
}

// Products returns every product.
func (s *Service) Products(actor model.User) ([]model.Product, error) {
	if err := allow(actor, auth.Read); err != nil {
		return nil, err
	}
	return s.store.Products(), nil
}

// Product returns the product with the ID.
func (s *Service) Product(actor model.User, id int64) (model.Product, error) {
	if err := allow(actor, auth.Read); err != nil {
		return model.Product{}, err
	}
	return s.store.Product(id)
}

// CreateProduct adds a product.
func (s *Service) CreateProduct(actor model.User, in ProductInput) (model.Product, error) {
	if err := allow(actor, auth.ManageProduct); err != nil {
		return model.Product{}, err
	}
	p := model.Product{
		Name:        strings.TrimSpace(in.Name),
		Description: in.Description,
		WIPLimit:    in.WIPLimit,
		CreatedAt:   s.Now(),
	}
	if err := p.Validate(); err != nil {
		return model.Product{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.store.CreateProduct(p)
}

// UpdateProduct changes a product's name, description or WIP limit.
func (s *Service) UpdateProduct(actor model.User, id int64, patch ProductPatch) (model.Product, error) {
	if err := allow(actor, auth.ManageProduct); err != nil {
		return model.Product{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	p, err := s.store.Product(id)
	if err != nil {
		return model.Product{}, err
	}
	if patch.Name != nil {
		p.Name = strings.TrimSpace(*patch.Name)
	}
	if patch.Description != nil {
		p.Description = *patch.Description
	}
	if patch.WIPLimit != nil {
		p.WIPLimit = *patch.WIPLimit
	}
	if err := p.Validate(); err != nil {
		return model.Product{}, err
	}
	if err := s.store.UpdateProduct(p); err != nil {
		return model.Product{}, err
	}
	return p, nil
}

// DeleteProduct deletes a product with its backlog and sprints. A product whose sprint is
// active cannot be deleted.
func (s *Service) DeleteProduct(actor model.User, id int64) error {
	if err := allow(actor, auth.ManageProduct); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := s.store.Product(id); err != nil {
		return err
	}
	if sp, ok := s.activeSprint(id); ok {
		return conflict("product %d has an active sprint, %q: close it first", id, sp.Name)
	}
	return s.store.DeleteProduct(id)
}
