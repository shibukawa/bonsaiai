package scrum

import (
	"encoding/json"
	"errors"
	"net/http"
)

// apiError is an error with its HTTP status and code.
type apiError struct {
	Status  int
	Code    string
	Message string
}

func (e *apiError) Error() string { return e.Message }

func badRequest(m string) error { return &apiError{http.StatusBadRequest, "bad_request", m} }
func notFound(m string) error   { return &apiError{http.StatusNotFound, "not_found", m} }
func conflict(m string) error   { return &apiError{http.StatusConflict, "conflict", m} }
func invalid(m string) error    { return &apiError{http.StatusUnprocessableEntity, "invalid", m} }

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, err error) {
	var e *apiError
	if !errors.As(err, &e) {
		e = &apiError{http.StatusInternalServerError, "internal", err.Error()}
	}
	writeJSON(w, e.Status, map[string]any{"error": map[string]string{"code": e.Code, "message": e.Message}})
}

// decode reads the JSON body of r into v.
func decode(r *http.Request, v any) error {
	if err := json.NewDecoder(r.Body).Decode(v); err != nil {
		return badRequest("the body is not valid JSON: " + err.Error())
	}
	return nil
}
