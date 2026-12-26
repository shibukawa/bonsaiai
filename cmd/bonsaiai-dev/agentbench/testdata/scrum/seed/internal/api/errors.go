package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/service"
	"example.com/scrum/internal/store"
)

// Error codes, the "code" of an error response.
const (
	codeBadRequest   = "bad_request"
	codeUnauthorized = "unauthorized"
	codeForbidden    = "forbidden"
	codeNotFound     = "not_found"
	codeConflict     = "conflict"
	codeInvalid      = "invalid"
	codeInternal     = "internal"
)

// httpError is an error with the response it gives.
type httpError struct {
	status  int
	code    string
	message string
}

func (e *httpError) Error() string { return e.message }

// badRequest returns a 400 error: a body that is not the JSON expected.
func badRequest(format string, args ...any) error {
	return &httpError{status: http.StatusBadRequest, code: codeBadRequest, message: fmt.Sprintf(format, args...)}
}

var (
	errUnauthorized = &httpError{status: http.StatusUnauthorized, code: codeUnauthorized,
		message: "log in first: send Authorization: Bearer TOKEN"}
	errNoRoute = &httpError{status: http.StatusNotFound, code: codeNotFound, message: "no such API route"}
)

// errorBody is the JSON of an error response.
type errorBody struct {
	Error errorDetail `json:"error"`
}

type errorDetail struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	// Field is the field whose value was not accepted, for a 422.
	Field string `json:"field,omitempty"`
}

// describe returns the status and body of the response to an error.
func describe(err error) (int, errorBody) {
	var (
		he *httpError
		ve *model.ValidationError
		te *json.UnmarshalTypeError
	)
	switch {
	case errors.As(err, &he):
		return he.status, errorBody{errorDetail{Code: he.code, Message: he.message}}
	case errors.As(err, &ve):
		return http.StatusUnprocessableEntity, errorBody{errorDetail{Code: codeInvalid, Message: ve.Error(), Field: ve.Field}}
	case errors.As(err, &te):
		msg := fmt.Sprintf("%s: must be a %s, not %s", te.Field, te.Type, te.Value)
		return http.StatusUnprocessableEntity, errorBody{errorDetail{Code: codeInvalid, Message: msg, Field: te.Field}}
	case errors.Is(err, auth.ErrForbidden):
		return http.StatusForbidden, errorBody{errorDetail{Code: codeForbidden, Message: err.Error()}}
	case errors.Is(err, service.ErrUnknownUser):
		return http.StatusUnauthorized, errorBody{errorDetail{Code: codeUnauthorized, Message: err.Error()}}
	case errors.Is(err, store.ErrNotFound):
		return http.StatusNotFound, errorBody{errorDetail{Code: codeNotFound, Message: err.Error()}}
	case errors.Is(err, store.ErrDuplicate), service.IsConflict(err):
		return http.StatusConflict, errorBody{errorDetail{Code: codeConflict, Message: err.Error()}}
	}
	return http.StatusInternalServerError, errorBody{errorDetail{Code: codeInternal, Message: "internal error"}}
}

// writeError writes the response to an error, and logs it if it is not the client's.
func (s *Server) writeError(w http.ResponseWriter, r *http.Request, err error) {
	status, body := describe(err)
	if status == http.StatusInternalServerError {
		s.log.Error("request failed", "method", r.Method, "path", r.URL.Path, "err", err)
	}
	writeJSON(w, status, body)
}
