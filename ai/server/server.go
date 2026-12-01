// Package server is what the APIs of ai/server/... share when a program serves them: the API
// keys a request must carry, the web pages that may call them (CORS), and GET /health.
//
//	h := server.New(server.Options{Keys: []string{key}, Origins: []string{"http://localhost:3000"}, Open: openai.Open}, s)
//	http.ListenAndServe("127.0.0.1:8080", h)
//
// With Keys, a request carries one of them as OpenAI's clients send theirs (Authorization:
// Bearer KEY), as Anthropic's (x-api-key: KEY) or as Azure's (api-key: KEY); one without is
// answered 401 in OpenAI's form of an error. GET /health, a CORS preflight and the paths of Open
// need none. Without Keys, nothing is asked for: such a server is for the machine itself
// (Loopback).
package server

import (
	"crypto/subtle"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"slices"
	"strings"
)

// Options are how the APIs are served.
type Options struct {
	// Keys are the API keys a request must carry one of (none: no key is asked for).
	Keys []string
	// Origins are the origins of the web pages that may call the APIs from a browser
	// (http://localhost:3000); "*" any (none: no CORS headers, a browser refuses them).
	Origins []string
	// Open are paths served without a key: a path, or a prefix ending in /.
	Open []string
}

// API is an API's routes (openai.Server's Mount).
type API interface {
	Mount(mux *http.ServeMux)
}

// New is the handler of the APIs with the options' keys and CORS, and GET /health.
func New(o Options, apis ...API) http.Handler {
	mux := http.NewServeMux()
	for _, a := range apis {
		a.Mount(mux)
	}
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "ok\n") })
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if o.cors(w, r) {
			return // a preflight, answered
		}
		if !o.open(r.URL.Path) && !o.allowed(r) {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("WWW-Authenticate", `Bearer realm="bonsaiai"`)
			w.WriteHeader(http.StatusUnauthorized)
			json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{
				"message": "an API key is wanted: Authorization: Bearer KEY (the server's --api-key)", "type": "invalid_request_error", "code": "invalid_api_key"}})
			return
		}
		mux.ServeHTTP(w, r)
	})
}

// open reports whether the path is served without a key.
func (o Options) open(path string) bool {
	if path == "/health" {
		return true
	}
	for _, p := range o.Open {
		if path == p || strings.HasSuffix(p, "/") && strings.HasPrefix(path, p) {
			return true
		}
	}
	return false
}

// allowed reports whether the request carries one of the keys (any request, without keys).
func (o Options) allowed(r *http.Request) bool {
	if len(o.Keys) == 0 {
		return true
	}
	key := strings.TrimSpace(r.Header.Get("x-api-key"))
	if key == "" {
		key = strings.TrimSpace(r.Header.Get("api-key"))
	}
	if a := r.Header.Get("Authorization"); key == "" && len(a) > 7 && strings.EqualFold(a[:7], "bearer ") {
		key = strings.TrimSpace(a[7:])
	}
	if key == "" {
		return false
	}
	ok := 0
	for _, k := range o.Keys {
		ok |= subtle.ConstantTimeCompare([]byte(k), []byte(key))
	}
	return ok == 1
}

// cors writes the CORS headers for a request from an allowed origin, and answers its preflight
// (OPTIONS): it reports whether it did.
func (o Options) cors(w http.ResponseWriter, r *http.Request) bool {
	origin := r.Header.Get("Origin")
	if origin == "" || !(slices.Contains(o.Origins, "*") || slices.Contains(o.Origins, origin)) {
		return false
	}
	h := w.Header()
	h.Set("Access-Control-Allow-Origin", origin)
	h.Add("Vary", "Origin")
	if r.Method != http.MethodOptions || r.Header.Get("Access-Control-Request-Method") == "" {
		return false
	}
	h.Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
	headers := r.Header.Get("Access-Control-Request-Headers")
	if headers == "" {
		headers = "Authorization, Content-Type, X-Api-Key"
	}
	h.Set("Access-Control-Allow-Headers", headers)
	h.Set("Access-Control-Max-Age", "600")
	w.WriteHeader(http.StatusNoContent)
	return true
}

// Loopback reports whether addr (HOST:PORT, as http.Server takes it) listens on the machine's
// loopback alone: localhost, 127.0.0.0/8 or ::1. ":8080" listens on every address: not.
func Loopback(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		host = addr
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(strings.Trim(host, "[]"))
	return ip != nil && ip.IsLoopback()
}
