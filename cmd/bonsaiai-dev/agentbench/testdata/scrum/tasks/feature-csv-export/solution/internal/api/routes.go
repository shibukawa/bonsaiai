package api

import "net/http"

// routes registers the API's handlers.
func (s *Server) routes(mux *http.ServeMux) {
	mux.Handle("POST /api/login", s.public(s.login))
	mux.Handle("GET /api/me", s.authed(s.me))

	mux.Handle("GET /api/users", s.authed(s.listUsers))
	mux.Handle("POST /api/users", s.authed(s.createUser))

	mux.Handle("GET /api/products", s.authed(s.listProducts))
	mux.Handle("POST /api/products", s.authed(s.createProduct))
	mux.Handle("GET /api/products/{id}", s.authed(s.getProduct))
	mux.Handle("PATCH /api/products/{id}", s.authed(s.updateProduct))
	mux.Handle("DELETE /api/products/{id}", s.authed(s.deleteProduct))

	mux.Handle("GET /api/products/{id}/items", s.authed(s.listItems))
	mux.Handle("GET /api/products/{id}/items.csv", s.authed(s.exportItems))
	mux.Handle("POST /api/products/{id}/items", s.authed(s.createItem))
	mux.Handle("GET /api/items/{id}", s.authed(s.getItem))
	mux.Handle("PATCH /api/items/{id}", s.authed(s.updateItem))
	mux.Handle("DELETE /api/items/{id}", s.authed(s.deleteItem))
	mux.Handle("POST /api/items/{id}/move", s.authed(s.moveItem))
	mux.Handle("POST /api/items/{id}/status", s.authed(s.changeStatus))

	mux.Handle("GET /api/items/{id}/tasks", s.authed(s.listTasks))
	mux.Handle("POST /api/items/{id}/tasks", s.authed(s.createTask))
	mux.Handle("PATCH /api/tasks/{id}", s.authed(s.updateTask))
	mux.Handle("DELETE /api/tasks/{id}", s.authed(s.deleteTask))

	mux.Handle("GET /api/items/{id}/comments", s.authed(s.listComments))
	mux.Handle("POST /api/items/{id}/comments", s.authed(s.createComment))

	mux.Handle("GET /api/products/{id}/sprints", s.authed(s.listSprints))
	mux.Handle("POST /api/products/{id}/sprints", s.authed(s.createSprint))
	mux.Handle("GET /api/sprints/{id}", s.authed(s.getSprint))
	mux.Handle("PATCH /api/sprints/{id}", s.authed(s.updateSprint))
	mux.Handle("POST /api/sprints/{id}/items", s.authed(s.addSprintItem))
	mux.Handle("DELETE /api/sprints/{id}/items/{item}", s.authed(s.removeSprintItem))
	mux.Handle("POST /api/sprints/{id}/start", s.authed(s.startSprint))
	mux.Handle("POST /api/sprints/{id}/close", s.authed(s.closeSprint))

	mux.Handle("GET /api/sprints/{id}/burndown", s.authed(s.burndown))
	mux.Handle("GET /api/sprints/{id}/summary", s.authed(s.summary))
	mux.Handle("GET /api/products/{id}/velocity", s.authed(s.velocity))

	mux.Handle("/api/", s.public(func(w http.ResponseWriter, r *http.Request) error {
		return errNoRoute
	}))
}
