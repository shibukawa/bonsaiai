package web

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestHandlerServesThePage(t *testing.T) {
	tests := []struct {
		path        string
		contentType string
		holds       string
	}{
		{"/", "text/html", `<script src="app.js">`},
		{"/app.js", "javascript", "async function api("},
		{"/style.css", "text/css", ".backlog"},
	}
	h := Handler()
	for _, tt := range tests {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest("GET", tt.path, nil))
		if rec.Code != http.StatusOK {
			t.Errorf("%s: status %d", tt.path, rec.Code)
			continue
		}
		if ct := rec.Header().Get("Content-Type"); !strings.Contains(ct, tt.contentType) {
			t.Errorf("%s: Content-Type %q, want %q", tt.path, ct, tt.contentType)
		}
		body, _ := io.ReadAll(rec.Body)
		if !strings.Contains(string(body), tt.holds) {
			t.Errorf("%s does not hold %q", tt.path, tt.holds)
		}
	}
}

func TestHandlerMissingFile(t *testing.T) {
	rec := httptest.NewRecorder()
	Handler().ServeHTTP(rec, httptest.NewRequest("GET", "/missing.js", nil))
	if rec.Code != http.StatusNotFound {
		t.Fatalf("status %d, want 404", rec.Code)
	}
}
