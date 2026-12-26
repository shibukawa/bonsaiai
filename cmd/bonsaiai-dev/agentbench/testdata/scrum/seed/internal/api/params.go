package api

import (
	"fmt"
	"net/http"
	"strconv"

	"example.com/scrum/internal/model"
)

// pathID returns the ID in a path parameter. An ID that is not a positive number names no
// record: it is a 404.
func pathID(r *http.Request, name string) (int64, error) {
	s := r.PathValue(name)
	id, err := strconv.ParseInt(s, 10, 64)
	if err != nil || id <= 0 {
		return 0, &httpError{status: http.StatusNotFound, code: codeNotFound,
			message: fmt.Sprintf("%q is not an ID", s)}
	}
	return id, nil
}

// queryInt returns the integer in a query parameter, 0 if it is absent.
func queryInt(r *http.Request, name string) (int, error) {
	s := r.URL.Query().Get(name)
	if s == "" {
		return 0, nil
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0, model.Invalid(name, "%q is not a number", s)
	}
	return n, nil
}

// parseDate reads a date field of a request, "" being no date.
func parseDate(field, s string) (model.Date, error) {
	if s == "" {
		return model.Date{}, nil
	}
	d, err := model.ParseDate(s)
	if err != nil {
		return model.Date{}, model.Invalid(field, "%v", err)
	}
	return d, nil
}
