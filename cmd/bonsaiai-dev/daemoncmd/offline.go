package daemoncmd

import (
	"fmt"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"
)

// recorder is bonsaiai-dev daemon --offline's stand-in for the network: an HTTP server here that
// is bonsaiaid's source (BONSAIAI_MODEL_SOURCE) and its proxy (HTTPS_PROXY, HTTP_PROXY: Hugging Face
// and any other host), records every request, answers 404 and refuses a proxy's tunnel. A run
// of prepared models sends it none.
type recorder struct {
	srv  *http.Server
	url  string
	mu   sync.Mutex
	seen []string
}

func startRecorder() (*recorder, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, fmt.Errorf("bonsaiai-dev daemon --offline: %w", err)
	}
	r := &recorder{url: "http://" + ln.Addr().String()}
	r.srv = &http.Server{Handler: http.HandlerFunc(r.serve), ReadHeaderTimeout: 10 * time.Second}
	go r.srv.Serve(ln)
	return r, nil
}

func (r *recorder) serve(w http.ResponseWriter, req *http.Request) {
	r.mu.Lock()
	r.seen = append(r.seen, fmt.Sprintf("%s %s %s", req.Method, req.Host, req.URL.RequestURI()))
	r.mu.Unlock()
	if req.Method == http.MethodConnect {
		w.WriteHeader(http.StatusForbidden)
		return
	}
	w.WriteHeader(http.StatusNotFound)
}

// requests are the requests recorded, in order.
func (r *recorder) requests() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.seen...)
}

func (r *recorder) close() { r.srv.Close() }

// environ is env with the recorder for the source (the only one: the others of the environment
// taken out, none written back to) and the proxy, and Hugging Face read after it, so that a
// request for anything goes to the recorder. The variables of the environment win over the .env
// files' (internal/envfile), which are left as they are.
func (r *recorder) environ(env []string) []string {
	var out []string
	for _, kv := range env {
		k, _, _ := strings.Cut(kv, "=")
		switch {
		case strings.HasPrefix(k, "BONSAIAI_MODEL_SOURCE"), k == "BONSAIAI_MODEL_HUGGING_FACE",
			strings.EqualFold(k, "HTTPS_PROXY"), strings.EqualFold(k, "HTTP_PROXY"), strings.EqualFold(k, "NO_PROXY"), strings.EqualFold(k, "ALL_PROXY"):
			continue
		}
		out = append(out, kv)
	}
	return append(out, "BONSAIAI_MODEL_SOURCE="+r.url+"/llm/", "BONSAIAI_MODEL_HUGGING_FACE=true",
		"HTTPS_PROXY="+r.url, "HTTP_PROXY="+r.url, "https_proxy="+r.url, "http_proxy="+r.url, "NO_PROXY=", "no_proxy=")
}
