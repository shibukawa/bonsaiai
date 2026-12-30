package api

import (
	"net/http"

	"example.com/scrum/internal/model"
	"example.com/scrum/internal/service"
)

type productsResponse struct {
	Products []model.Product `json:"products"`
}

type productRequest struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	WIPLimit    int    `json:"wip_limit"`
}

type productPatchRequest struct {
	Name        *string `json:"name"`
	Description *string `json:"description"`
	WIPLimit    *int    `json:"wip_limit"`
}

// listProducts handles GET /api/products.
func (s *Server) listProducts(w http.ResponseWriter, r *http.Request, actor model.User) error {
	products, err := s.svc.Products(actor)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, productsResponse{Products: products})
	return nil
}

// createProduct handles POST /api/products.
func (s *Server) createProduct(w http.ResponseWriter, r *http.Request, actor model.User) error {
	var req productRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	p, err := s.svc.CreateProduct(actor, service.ProductInput{Name: req.Name, Description: req.Description, WIPLimit: req.WIPLimit})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusCreated, p)
	return nil
}

// getProduct handles GET /api/products/{id}.
func (s *Server) getProduct(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	p, err := s.svc.Product(actor, id)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, p)
	return nil
}

// updateProduct handles PATCH /api/products/{id}.
func (s *Server) updateProduct(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	var req productPatchRequest
	if err := decode(r, &req); err != nil {
		return err
	}
	p, err := s.svc.UpdateProduct(actor, id, service.ProductPatch{Name: req.Name, Description: req.Description, WIPLimit: req.WIPLimit})
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, p)
	return nil
}

// deleteProduct handles DELETE /api/products/{id}.
func (s *Server) deleteProduct(w http.ResponseWriter, r *http.Request, actor model.User) error {
	id, err := pathID(r, "id")
	if err != nil {
		return err
	}
	if err := s.svc.DeleteProduct(actor, id); err != nil {
		return err
	}
	noContent(w)
	return nil
}
