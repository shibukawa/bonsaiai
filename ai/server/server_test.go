package server

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type api struct{}

func (api) Mount(mux *http.ServeMux) {
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "models") })
	mux.HandleFunc("GET /v1/images/files/{name}", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "picture") })
}

func do(t *testing.T, h http.Handler, method, path string, headers map[string]string) (int, http.Header, string) {
	t.Helper()
	r := httptest.NewRequest(method, path, nil)
	for k, v := range headers {
		r.Header.Set(k, v)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w.Code, w.Header(), w.Body.String()
}

// With keys, a request carries one in any of the clients' headers; /health and Open need none.
func TestKeys(t *testing.T) {
	h := New(Options{Keys: []string{"k1", "k2"}, Open: []string{"/v1/images/files/"}}, api{})
	for _, c := range []struct {
		path    string
		headers map[string]string
		code    int
	}{
		{"/v1/models", nil, 401},
		{"/v1/models", map[string]string{"Authorization": "Bearer k2"}, 200},
		{"/v1/models", map[string]string{"Authorization": "bearer k1"}, 200},
		{"/v1/models", map[string]string{"Authorization": "Bearer nope"}, 401},
		{"/v1/models", map[string]string{"x-api-key": "k1"}, 200},
		{"/v1/models", map[string]string{"api-key": "k2"}, 200},
		{"/v1/models", map[string]string{"Authorization": "Basic azE="}, 401},
		{"/health", nil, 200},
		{"/v1/images/files/img-abc.png", nil, 200},
	} {
		code, _, body := do(t, h, "GET", c.path, c.headers)
		if code != c.code {
			t.Errorf("%s %v: %d %s, want %d", c.path, c.headers, code, body, c.code)
		}
		if code == 401 && !strings.Contains(body, "invalid_api_key") {
			t.Errorf("401 body %s", body)
		}
	}
	// without keys, any request
	if code, _, _ := do(t, New(Options{}, api{}), "GET", "/v1/models", nil); code != 200 {
		t.Errorf("no keys: %d", code)
	}
}

// An allowed origin gets the CORS headers and its preflight, without a key; another none.
func TestCORS(t *testing.T) {
	h := New(Options{Keys: []string{"k"}, Origins: []string{"http://localhost:3000"}}, api{})
	code, hd, _ := do(t, h, "OPTIONS", "/v1/models", map[string]string{"Origin": "http://localhost:3000",
		"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization, content-type"})
	if code != 204 || hd.Get("Access-Control-Allow-Origin") != "http://localhost:3000" || hd.Get("Access-Control-Allow-Headers") != "authorization, content-type" {
		t.Errorf("preflight %d %v", code, hd)
	}
	code, hd, _ = do(t, h, "GET", "/v1/models", map[string]string{"Origin": "http://localhost:3000", "Authorization": "Bearer k"})
	if code != 200 || hd.Get("Access-Control-Allow-Origin") != "http://localhost:3000" {
		t.Errorf("request %d %v", code, hd)
	}
	code, hd, _ = do(t, h, "OPTIONS", "/v1/models", map[string]string{"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
	if code != 401 || hd.Get("Access-Control-Allow-Origin") != "" {
		t.Errorf("another origin %d %v", code, hd)
	}
	if _, hd, _ := do(t, New(Options{Origins: []string{"*"}}, api{}), "GET", "/v1/models", map[string]string{"Origin": "http://any"}); hd.Get("Access-Control-Allow-Origin") != "http://any" {
		t.Errorf("* %v", hd)
	}
}

func TestLoopback(t *testing.T) {
	for addr, want := range map[string]bool{"127.0.0.1:8080": true, "localhost:8080": true, "[::1]:8080": true, "127.1.2.3:80": true,
		":8080": false, "0.0.0.0:8080": false, "192.168.1.5:8080": false, "[::]:8080": false, "example.com:80": false} {
		if Loopback(addr) != want {
			t.Errorf("Loopback(%q) = %v", addr, !want)
		}
	}
}
