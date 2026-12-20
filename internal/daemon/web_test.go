package daemon

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func guarded(t *testing.T) (http.Handler, string) {
	t.Helper()
	token := strings.Repeat("ab", 32)
	ok := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "page") })
	return webGuard{token: token, next: ok}, token
}

func TestWebGuard(t *testing.T) {
	g, token := guarded(t)
	do := func(method, target string, set func(*http.Request)) *httptest.ResponseRecorder {
		r := httptest.NewRequest(method, target, nil)
		r.Host = "127.0.0.1:8424"
		if set != nil {
			set(r)
		}
		w := httptest.NewRecorder()
		g.ServeHTTP(w, r)
		return w
	}

	// no token: the page that says how to open it, the API's error
	if w := do("GET", "/", nil); w.Code != http.StatusUnauthorized || !strings.Contains(w.Body.String(), "bonsaiai ui") {
		t.Fatalf("no token: %d %q", w.Code, w.Body.String())
	}
	if w := do("GET", "/api/status", nil); w.Code != http.StatusUnauthorized || !strings.Contains(w.Body.String(), `"error"`) {
		t.Fatalf("no token, API: %d %q", w.Code, w.Body.String())
	}
	if w := do("GET", "/?token=wrong", nil); w.Code != http.StatusUnauthorized {
		t.Fatalf("a wrong token: %d", w.Code)
	}

	// the token in the address: a cookie, and the address without it
	w := do("GET", "/?token="+token+"&x=1", nil)
	if w.Code != http.StatusSeeOther || w.Header().Get("Location") != "/?x=1" {
		t.Fatalf("the token in the address: %d, to %q", w.Code, w.Header().Get("Location"))
	}
	cookies := w.Result().Cookies()
	if len(cookies) != 1 || cookies[0].Name != WebCookie || cookies[0].Value != token || !cookies[0].HttpOnly || cookies[0].SameSite != http.SameSiteStrictMode {
		t.Fatalf("cookie %+v", cookies)
	}
	withCookie := func(r *http.Request) { r.AddCookie(&http.Cookie{Name: WebCookie, Value: token}) }
	if w := do("GET", "/api/status", withCookie); w.Code != http.StatusOK || w.Body.String() != "page" {
		t.Fatalf("with the cookie: %d %q", w.Code, w.Body.String())
	}
	if w := do("GET", "/api/status", func(r *http.Request) { r.Header.Set("Authorization", "Bearer "+token) }); w.Code != http.StatusOK {
		t.Fatalf("with the bearer: %d", w.Code)
	}
	if w := do("GET", "/api/status", func(r *http.Request) { r.Header.Set("Authorization", "Bearer nope") }); w.Code != http.StatusUnauthorized {
		t.Fatalf("a wrong bearer: %d", w.Code)
	}

	// a name that is not of the loopback (DNS rebinding) is refused, token or not
	if w := do("GET", "/api/status", func(r *http.Request) { withCookie(r); r.Host = "evil.example:8424" }); w.Code != http.StatusForbidden {
		t.Fatalf("another host: %d", w.Code)
	}
	for _, h := range []string{"localhost:8424", "[::1]:8424", "127.0.0.1"} {
		if w := do("GET", "/", func(r *http.Request) { withCookie(r); r.Host = h }); w.Code != http.StatusOK {
			t.Fatalf("host %s: %d", h, w.Code)
		}
	}

	// what changes something: from the page itself only
	if w := do("POST", "/api/remove", func(r *http.Request) { withCookie(r); r.Header.Set("Origin", "http://127.0.0.1:8424"); r.Header.Set("Sec-Fetch-Site", "same-origin") }); w.Code != http.StatusOK {
		t.Fatalf("a post of the page: %d", w.Code)
	}
	if w := do("POST", "/api/remove", func(r *http.Request) { withCookie(r); r.Header.Set("Origin", "https://evil.example") }); w.Code != http.StatusForbidden {
		t.Fatalf("a post of another origin: %d", w.Code)
	}
	if w := do("POST", "/api/remove", func(r *http.Request) { withCookie(r); r.Header.Set("Sec-Fetch-Site", "cross-site") }); w.Code != http.StatusForbidden {
		t.Fatalf("a cross-site post: %d", w.Code)
	}
	if w := do("POST", "/api/remove?token="+token, nil); w.Code != http.StatusUnauthorized {
		t.Fatalf("a post with the token in its address: %d", w.Code)
	}
}

func TestWebToken(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	t.Setenv("LOCALAPPDATA", dir)
	a, err := WebToken()
	if err != nil {
		t.Fatal(err)
	}
	b, err := WebToken()
	if err != nil || a != b || len(a) != 64 {
		t.Fatalf("tokens %q, %q (%v): want the same, 64 hex digits", a, b, err)
	}
	fi, err := os.Stat(WebTokenPath())
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Dir(WebTokenPath()) != filepath.Join(dir, "bonsaiai") {
		t.Fatalf("token at %s", WebTokenPath())
	}
	if perm := fi.Mode().Perm(); perm&0o077 != 0 && os.PathSeparator == '/' {
		t.Fatalf("token's mode %v: the user's alone", perm)
	}
	if u := WebURL("http://127.0.0.1:8424/", "a b"); u != "http://127.0.0.1:8424/?token=a+b" {
		t.Fatalf("WebURL %q", u)
	}
}

func TestWebAddr(t *testing.T) {
	for v, want := range map[string]string{"": DefaultWebAddr, "off": "", "OFF": "", "127.0.0.1:9000": "127.0.0.1:9000"} {
		t.Setenv(WebEnv, v)
		if got := WebAddr(); got != want {
			t.Errorf("%s=%q: %q, want %q", WebEnv, v, got, want)
		}
	}
	if _, err := listenWeb("0.0.0.0:0"); err == nil {
		t.Fatal("listened on every address: the loopback only")
	}
	ln, err := listenWeb("127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	// a port taken: another the system chooses
	ln2, err := listenWeb(ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer ln2.Close()
	if ln2.Addr().String() == ln.Addr().String() {
		t.Fatal("the same port twice")
	}
}

func TestLogRing(t *testing.T) {
	l := newLogRing(8)
	io.WriteString(l, "abc")
	if b, next := l.since(0); string(b) != "abc" || next != 3 {
		t.Fatalf("%q %d", b, next)
	}
	io.WriteString(l, "defghij")
	if b, next := l.since(3); string(b) != "defghij" || next != 10 {
		t.Fatalf("since 3: %q %d", b, next)
	}
	// what was dropped: what is kept
	if b, _ := l.since(0); string(b) != "cdefghij" {
		t.Fatalf("since 0: %q", b)
	}
	if b, next := l.since(10); len(b) != 0 || next != 10 {
		t.Fatalf("at the end: %q %d", b, next)
	}
	// an offset of an earlier supervisor (after the end): all that is kept
	if b, _ := l.since(99); string(b) != "cdefghij" {
		t.Fatalf("after the end: %q", b)
	}
}

// TestSupervisorWeb serves the web page beside the socket: the hello tells where, the page asks for
// the token, and an open stream (Watch) is in the page's handler.
func TestSupervisorWeb(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	t.Setenv("LOCALAPPDATA", dir)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	socket := filepath.Join(shortDir(t), "d.sock")
	var log bytes.Buffer
	var host WebHost
	s := &Supervisor{Socket: socket, Executable: exe, Log: &syncWriter{w: &log}, WebAddr: "127.0.0.1:0",
		Web: func(h WebHost) http.Handler {
			host = h
			return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b, next := h.Log(0)
				io.WriteString(w, h.Socket()+"|"+strings.TrimSpace(string(b))[:8]+"|"+strings.Repeat("x", int(min(next, 1))))
			})
		}}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- s.Run(ctx) }()
	defer func() {
		cancel()
		<-done
	}()
	c := NewClient(socket)
	var h Hello
	for i := 0; ; i++ {
		if h, err = c.Hello(context.Background()); err == nil && h.Web != "" {
			break
		}
		if i > 200 {
			t.Fatalf("no web page in the hello: %+v, %v\n%s", h, err, log.String())
		}
		time.Sleep(10 * time.Millisecond)
	}
	u, err := url.Parse(h.Web)
	if err != nil || u.Hostname() != "127.0.0.1" {
		t.Fatalf("web %q", h.Web)
	}
	resp, err := http.Get(h.Web + "api/x")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("without the token: %d", resp.StatusCode)
	}
	token, err := WebToken()
	if err != nil {
		t.Fatal(err)
	}
	req, _ := http.NewRequest("GET", h.Web+"api/x", nil)
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || string(body) != socket+"|bonsaiai|x" {
		t.Fatalf("with the token: %d %q", resp.StatusCode, body)
	}
	if host.Hello().Web != h.Web {
		t.Fatalf("the host's hello: %q", host.Hello().Web)
	}
	end := host.Watch()
	if s.watching.Load() != 1 {
		t.Fatal("Watch did not count")
	}
	end()
	end()
	if s.watching.Load() != 0 {
		t.Fatal("Watch's end counted twice, or not")
	}
}
