package api

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
)

// maxBody is the largest request body read, in bytes.
const maxBody = 1 << 20

// decode reads the JSON body of a request into v. Unknown fields and trailing data are
// errors; so is a value of the wrong type, which describe turns into a 422 of its field.
func decode(r *http.Request, v any) error {
	dec := json.NewDecoder(io.LimitReader(r.Body, maxBody+1))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		var te *json.UnmarshalTypeError
		switch {
		case errors.As(err, &te):
			return te
		case errors.Is(err, io.EOF):
			return badRequest("the request has no body: a JSON object is expected")
		}
		return badRequest("invalid JSON: %v", err)
	}
	if dec.More() {
		return badRequest("invalid JSON: one value expected")
	}
	return nil
}

// writeJSON writes v as the JSON body of a response.
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v) // the client may have gone; there is no one to tell
}

// noContent writes an empty 204 response.
func noContent(w http.ResponseWriter) {
	w.WriteHeader(http.StatusNoContent)
}
