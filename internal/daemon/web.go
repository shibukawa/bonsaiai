package daemon

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/envfile"
)

// The web page of bonsaiaid (docs/design/bonsaiaid-web.md): the supervisor serves it on a TCP port
// of the loopback, beside its socket, when Supervisor.Web gives it a handler (cmd/bonsaiaid gives
// internal/webui's; this package imports no package of models).

// WebEnv is where the supervisor serves its web page: an address of the loopback (HOST:PORT),
// "off" for none; DefaultWebAddr when unset. A port taken by another program falls back to one
// the system chooses (Hello.Web tells it).
const WebEnv = "BONSAIAI_DAEMON_WEB"

// DefaultWebAddr is where the web page is when WebEnv is unset.
const DefaultWebAddr = "127.0.0.1:8424"

// WebCookie is the cookie a browser keeps the token in once the page is opened with it.
const WebCookie = "bonsaiaid_token"

// WebHost is what the supervisor gives the web page's handler of itself.
type WebHost interface {
	// Socket is the supervisor's socket, which the handler is a client of.
	Socket() string
	// Hello is the supervisor's hello.
	Hello() Hello
	// Log is what the supervisor and the engine have logged since off (the offset of what was
	// written since it started), at most the last WebLogBytes; next is the offset after it.
	Log(off int64) (b []byte, next int64)
	// Watch counts a page that is open (an event stream): the supervisor does not exit idle
	// while one is. The function returned ends it.
	Watch() func()
}

// WebLogBytes is how much of the log the supervisor keeps for its web page.
const WebLogBytes = 512 << 10

// WebAddr is WebEnv: the address to serve the web page on, "" for none.
func WebAddr() string {
	v := strings.TrimSpace(os.Getenv(WebEnv))
	switch strings.ToLower(v) {
	case "":
		return DefaultWebAddr
	case "off", "0", "no", "false":
		return ""
	}
	return v
}

// WebTokenPath is the file of the web page's token: web-token in bonsaiai's settings directory,
// readable by the user alone.
func WebTokenPath() string { return filepath.Join(envfile.UserDir(), "web-token") }

// WebToken is the token the web page asks for, made the first time (WebTokenPath). It stays
// across starts, so that a page left open, and its bookmark, keep working.
func WebToken() (string, error) {
	p := WebTokenPath()
	if b, err := os.ReadFile(p); err == nil {
		if t := strings.TrimSpace(string(b)); len(t) >= 32 {
			return t, nil
		}
	} else if !errors.Is(err, fs.ErrNotExist) {
		return "", err
	}
	var raw [32]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return "", err
	}
	t := hex.EncodeToString(raw[:])
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return "", err
	}
	// another process may make it at the same time: the first file written wins
	f, err := os.OpenFile(p, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if errors.Is(err, fs.ErrExist) {
		return WebToken()
	}
	if err != nil {
		return "", err
	}
	_, err = f.WriteString(t + "\n")
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return "", err
	}
	return t, nil
}

// WebURL is the address of the page that opens it: base (Hello.Web) with the token, which the page
// takes into a cookie and drops from its address.
func WebURL(base, token string) string {
	return strings.TrimSuffix(base, "/") + "/?token=" + url.QueryEscape(token)
}

// listenWeb listens for the web page at addr, a loopback address: one taken falls back to a port
// the system chooses on the same host.
func listenWeb(addr string) (net.Listener, error) {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return nil, fmt.Errorf("%s=%s: %w", WebEnv, addr, err)
	}
	if !loopbackHost(host) {
		return nil, fmt.Errorf("%s=%s: the web page is served on the loopback only (127.0.0.1, ::1, localhost)", WebEnv, addr)
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		var errno error
		if ln, errno = net.Listen("tcp", net.JoinHostPort(host, "0")); errno != nil {
			return nil, err
		}
	}
	return ln, nil
}

func loopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// webGuard lets a request to the web page through when it is of this machine's browser and the
// user: a Host header of the loopback (a page of another site that a DNS name of its own points
// at 127.0.0.1 is not), the token (as a bearer, the cookie, or ?token= once, which sets the cookie),
// and for what changes something no page of another origin.
type webGuard struct {
	token string
	next  http.Handler
}

func (g webGuard) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	host, _, err := net.SplitHostPort(r.Host)
	if err != nil {
		host = r.Host
	}
	host = strings.Trim(host, "[]")
	if !loopbackHost(host) {
		http.Error(w, "bonsaiaid: not this machine's address", http.StatusForbidden)
		return
	}
	if q := r.URL.Query().Get("token"); q != "" && (r.Method == http.MethodGet || r.Method == http.MethodHead) {
		if !g.match(q) {
			g.denied(w, r)
			return
		}
		http.SetCookie(w, &http.Cookie{Name: WebCookie, Value: g.token, Path: "/", HttpOnly: true, SameSite: http.SameSiteStrictMode, MaxAge: 400 * 24 * 3600})
		u := *r.URL
		v := u.Query()
		v.Del("token")
		u.RawQuery = v.Encode()
		http.Redirect(w, r, u.RequestURI(), http.StatusSeeOther)
		return
	}
	if !g.authorized(r) {
		g.denied(w, r)
		return
	}
	if !safeMethod(r.Method) && !sameOrigin(r) {
		http.Error(w, "bonsaiaid: a request from another site", http.StatusForbidden)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Frame-Options", "DENY")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")
	g.next.ServeHTTP(w, r)
}

func (g webGuard) match(t string) bool {
	return subtle.ConstantTimeCompare([]byte(t), []byte(g.token)) == 1
}

func (g webGuard) authorized(r *http.Request) bool {
	if a, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer "); ok {
		return g.match(strings.TrimSpace(a))
	}
	if c, err := r.Cookie(WebCookie); err == nil {
		return g.match(c.Value)
	}
	return false
}

func (g webGuard) denied(w http.ResponseWriter, r *http.Request) {
	if strings.HasPrefix(r.URL.Path, "/api/") || r.Method != http.MethodGet {
		WriteError(w, http.StatusUnauthorized, "bonsaiaid: open the page with bonsaiai ui")
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(http.StatusUnauthorized)
	io.WriteString(w, `<!doctype html><meta charset="utf-8"><title>bonsaiaid</title>
<body style="font-family:system-ui;margin:3em">
<h1>bonsaiaid</h1>
<p>Open this page with <code>bonsaiai ui</code>: it brings the token the page asks for.</p>
<p>このページは <code>bonsaiai ui</code> で開いてください (ページが求めるトークンを付けて開きます)。</p>
</body>`)
}

func safeMethod(m string) bool {
	return m == http.MethodGet || m == http.MethodHead || m == http.MethodOptions
}

// sameOrigin reports whether a request that changes something comes from the page itself: its
// Origin (when the browser sends one) is the page's, and Sec-Fetch-Site says none other.
func sameOrigin(r *http.Request) bool {
	switch r.Header.Get("Sec-Fetch-Site") {
	case "", "same-origin", "none":
	default:
		return false
	}
	o := r.Header.Get("Origin")
	if o == "" {
		return true // not a browser's (curl with the bearer), or a navigation of its own
	}
	u, err := url.Parse(o)
	return err == nil && u.Host == r.Host
}

// logRing keeps the last of what is written to it, and how much was written in all.
type logRing struct {
	mu    sync.Mutex
	buf   []byte
	total int64 // bytes written since the start; buf ends there
	size  int
}

func newLogRing(size int) *logRing { return &logRing{size: size} }

func (l *logRing) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.buf = append(l.buf, p...)
	if over := len(l.buf) - l.size; over > 0 {
		l.buf = append(l.buf[:0], l.buf[over:]...)
	}
	l.total += int64(len(p))
	return len(p), nil
}

// since is what was written after off (all that is kept when off is before it, nothing when off
// is after the end) and the end's offset.
func (l *logRing) since(off int64) ([]byte, int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	start := l.total - int64(len(l.buf))
	if off < start || off > l.total {
		off = start
	}
	return append([]byte(nil), l.buf[off-start:]...), l.total
}

// webHost is the supervisor as its web page sees it.
type webHost struct{ s *Supervisor }

func (h webHost) Socket() string { return h.s.Socket }
func (h webHost) Hello() Hello   { return h.s.hello() }
func (h webHost) Log(off int64) ([]byte, int64) {
	if h.s.logs == nil {
		return nil, 0
	}
	return h.s.logs.since(off)
}

func (h webHost) Watch() func() {
	h.s.watching.Add(1)
	var once sync.Once
	return func() {
		once.Do(func() {
			h.s.last.Store(time.Now().UnixNano())
			h.s.watching.Add(-1)
		})
	}
}

// serveWeb serves the web page on its address (WebAddr) until the supervisor's server ends: the
// address it took goes in the hello. A web page that cannot be served is logged, not an error:
// the socket's clients are what bonsaiaid is for.
func (s *Supervisor) serveWeb() {
	addr := s.WebAddr
	if addr == "" {
		return
	}
	token, err := WebToken()
	if err != nil {
		fmt.Fprintf(s.Log, "bonsaiaid: no web page: its token: %v\n", err)
		return
	}
	ln, err := listenWeb(addr)
	if err != nil {
		fmt.Fprintf(s.Log, "bonsaiaid: no web page: %v\n", err)
		return
	}
	h := s.Web(webHost{s})
	srv := &http.Server{
		Handler:           webGuard{token: token, next: s.touch(h)},
		ReadHeaderTimeout: 10 * time.Second,
	}
	s.mu.Lock()
	s.webURL = "http://" + ln.Addr().String() + "/"
	s.webSrv = srv
	s.mu.Unlock()
	if a := ln.Addr().String(); a != addr {
		fmt.Fprintf(s.Log, "bonsaiaid: %s is taken; the web page is on %s\n", addr, a)
	}
	fmt.Fprintf(s.Log, "bonsaiaid: web page on %s (bonsaiai ui opens it)\n", s.webURL)
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintf(s.Log, "bonsaiaid: web page: %v\n", err)
		}
	}()
}

// touch marks the time of each request of the web page as the last request's, without counting
// it as one going on (an open page's stream would keep the engine from being started again with
// changed settings: Watch keeps the supervisor alone).
func (s *Supervisor) touch(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.last.Store(time.Now().UnixNano())
		h.ServeHTTP(w, r)
	})
}
