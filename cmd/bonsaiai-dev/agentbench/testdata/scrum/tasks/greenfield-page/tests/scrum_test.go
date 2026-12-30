package scrum_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"

	"example.com/scrum"
)

// api is a new, empty service under test.
type api struct {
	t   *testing.T
	srv *httptest.Server
}

func newAPI(t *testing.T) *api {
	t.Helper()
	srv := httptest.NewServer(scrum.NewHandler())
	t.Cleanup(srv.Close)
	return &api{t: t, srv: srv}
}

// resp is a response: its status, Content-Type and body (decoded loosely when it is JSON).
type resp struct {
	status int
	ctype  string
	raw    []byte
	body   any
}

func (r resp) obj() map[string]any {
	m, _ := r.body.(map[string]any)
	return m
}

func (r resp) list() []map[string]any {
	a, _ := r.body.([]any)
	out := []map[string]any{}
	for _, v := range a {
		m, _ := v.(map[string]any)
		out = append(out, m)
	}
	return out
}

// do sends body (a string as it is, anything else as JSON; nil: none).
func (a *api) do(method, path string, body any) resp {
	a.t.Helper()
	var rd io.Reader
	switch b := body.(type) {
	case nil:
	case string:
		rd = strings.NewReader(b)
	default:
		j, err := json.Marshal(b)
		if err != nil {
			a.t.Fatal(err)
		}
		rd = bytes.NewReader(j)
	}
	req, err := http.NewRequest(method, a.srv.URL+path, rd)
	if err != nil {
		a.t.Fatal(err)
	}
	if rd != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		a.t.Fatalf("%s %s: %v", method, path, err)
	}
	defer res.Body.Close()
	raw, _ := io.ReadAll(res.Body)
	r := resp{status: res.StatusCode, ctype: res.Header.Get("Content-Type"), raw: raw}
	if len(bytes.TrimSpace(raw)) > 0 {
		json.Unmarshal(raw, &r.body)
	}
	return r
}

// want checks the status of r.
func (a *api) want(r resp, status int, what string) {
	a.t.Helper()
	if r.status != status {
		a.t.Fatalf("%s: status %d, want %d (body %s)", what, r.status, status, r.raw)
	}
}

// num is the number field k of m (-1 if it is not a number).
func num(m map[string]any, k string) float64 {
	f, ok := m[k].(float64)
	if !ok {
		return -1
	}
	return f
}

func str(m map[string]any, k string) string {
	s, _ := m[k].(string)
	return s
}

func id(m map[string]any) int { return int(num(m, "id")) }

// create makes an item and returns it.
func (a *api) create(body map[string]any) map[string]any {
	a.t.Helper()
	r := a.do("POST", "/api/items", body)
	a.want(r, 201, fmt.Sprintf("POST /api/items %v", body))
	return r.obj()
}

func (a *api) item(title string) map[string]any {
	a.t.Helper()
	return a.create(map[string]any{"title": title})
}

// titles is the titles of GET path in order.
func (a *api) titles(path string) []string {
	a.t.Helper()
	r := a.do("GET", path, nil)
	a.want(r, 200, "GET "+path)
	out := []string{}
	for _, m := range r.list() {
		out = append(out, str(m, "title"))
	}
	return out
}

// wantOrder checks the backlog's order and that its ranks are 1..n.
func (a *api) wantOrder(want ...string) {
	a.t.Helper()
	r := a.do("GET", "/api/items", nil)
	a.want(r, 200, "GET /api/items")
	var got []string
	for i, m := range r.list() {
		got = append(got, str(m, "title"))
		if num(m, "rank") != float64(i+1) {
			a.t.Errorf("item %d of the list has rank %v", i+1, m["rank"])
		}
	}
	if strings.Join(got, " ") != strings.Join(want, " ") {
		a.t.Fatalf("backlog %v, want %v", got, want)
	}
}

// wantError checks an error response: the status and the shape of the body.
func wantError(t *testing.T, r resp, status int) {
	t.Helper()
	if r.status != status {
		t.Fatalf("status %d, want %d (body %s)", r.status, status, r.raw)
	}
	e, _ := r.obj()["error"].(map[string]any)
	if e == nil || str(e, "code") == "" {
		t.Fatalf("body %s: want {\"error\": {\"code\": ..., \"message\": ...}}", r.raw)
	}
	if _, ok := e["message"].(string); !ok {
		t.Fatalf("body %s: the error has no message", r.raw)
	}
}

// abcd makes the items A B C D.
func (a *api) abcd() map[string]int {
	ids := map[string]int{}
	for _, n := range []string{"A", "B", "C", "D"} {
		ids[n] = id(a.item(n))
	}
	return ids
}

// rankOf is the rank of the item i in GET /api/items (-1 if it is not there).
func (a *api) rankOf(i int) float64 {
	a.t.Helper()
	r := a.do("GET", "/api/items", nil)
	for _, m := range r.list() {
		if id(m) == i {
			return num(m, "rank")
		}
	}
	return -1
}

func TestCreate(t *testing.T) {
	t.Run("201 and the item", func(t *testing.T) {
		a := newAPI(t)
		r := a.do("POST", "/api/items", map[string]any{"title": "Log in", "kind": "bug", "points": 3})
		a.want(r, 201, "POST")
		m := r.obj()
		if id(m) <= 0 || str(m, "title") != "Log in" || str(m, "kind") != "bug" || num(m, "points") != 3 || num(m, "rank") != 1 {
			t.Fatalf("item %s", r.raw)
		}
		if !strings.HasPrefix(r.ctype, "application/json") {
			t.Fatalf("Content-Type %q", r.ctype)
		}
	})
	t.Run("defaults", func(t *testing.T) {
		a := newAPI(t)
		m := a.item("Log in")
		if str(m, "kind") != "story" || num(m, "points") != 0 || num(m, "rank") != 1 {
			t.Fatalf("item %v", m)
		}
	})
	t.Run("new items go to the bottom", func(t *testing.T) {
		a := newAPI(t)
		for i, n := range []string{"A", "B", "C"} {
			if m := a.item(n); num(m, "rank") != float64(i+1) {
				t.Fatalf("%s: rank %v", n, m["rank"])
			}
		}
		a.wantOrder("A", "B", "C")
	})
	t.Run("ids differ", func(t *testing.T) {
		a := newAPI(t)
		seen := map[int]bool{}
		for range 5 {
			i := id(a.item("x"))
			if i <= 0 || seen[i] {
				t.Fatalf("id %d", i)
			}
			seen[i] = true
		}
	})
	t.Run("every allowed estimate and kind", func(t *testing.T) {
		a := newAPI(t)
		for _, p := range []int{0, 1, 2, 3, 5, 8, 13, 21} {
			if m := a.create(map[string]any{"title": "x", "points": p}); num(m, "points") != float64(p) {
				t.Fatalf("points %d: %v", p, m["points"])
			}
		}
		for _, k := range []string{"story", "bug", "chore"} {
			if m := a.create(map[string]any{"title": "x", "kind": k}); str(m, "kind") != k {
				t.Fatalf("kind %s: %v", k, m["kind"])
			}
		}
	})
	t.Run("each handler is a new backlog", func(t *testing.T) {
		a := newAPI(t)
		a.item("A")
		b := newAPI(t)
		if got := b.titles("/api/items"); len(got) != 0 {
			t.Fatalf("a new handler has %v", got)
		}
	})
	for _, c := range []struct {
		name string
		body any
		code int
	}{
		{"no title", map[string]any{"kind": "bug"}, 422},
		{"blank title", map[string]any{"title": "  "}, 422},
		{"unknown kind", map[string]any{"title": "x", "kind": "epic"}, 422},
		{"points 4", map[string]any{"title": "x", "points": 4}, 422},
		{"points -1", map[string]any{"title": "x", "points": -1}, 422},
		{"bad JSON", `{"title": `, 400},
	} {
		t.Run(c.name+" is refused", func(t *testing.T) {
			a := newAPI(t)
			wantError(t, a.do("POST", "/api/items", c.body), c.code)
			if got := a.titles("/api/items"); len(got) != 0 {
				t.Fatalf("the backlog has %v", got)
			}
		})
	}
}

func TestErrorCodes(t *testing.T) {
	for _, c := range []struct {
		code string
		call func(a *api) resp
	}{
		{"bad_request", func(a *api) resp { return a.do("POST", "/api/items", "{") }},
		{"not_found", func(a *api) resp { return a.do("DELETE", "/api/items/999", nil) }},
		{"invalid", func(a *api) resp { return a.do("POST", "/api/items", map[string]any{"title": ""}) }},
	} {
		t.Run(c.code, func(t *testing.T) {
			a := newAPI(t)
			r := c.call(a)
			e, _ := r.obj()["error"].(map[string]any)
			if str(e, "code") != c.code {
				t.Fatalf("body %s: want the code %q", r.raw, c.code)
			}
			if !strings.HasPrefix(r.ctype, "application/json") {
				t.Fatalf("Content-Type %q", r.ctype)
			}
		})
	}
}

func TestList(t *testing.T) {
	t.Run("empty is []", func(t *testing.T) {
		a := newAPI(t)
		r := a.do("GET", "/api/items", nil)
		a.want(r, 200, "GET")
		if l, ok := r.body.([]any); !ok || len(l) != 0 {
			t.Fatalf("body %s, want []", r.raw)
		}
		if !strings.HasPrefix(r.ctype, "application/json") {
			t.Fatalf("Content-Type %q", r.ctype)
		}
	})
	t.Run("the fields", func(t *testing.T) {
		a := newAPI(t)
		a.create(map[string]any{"title": "A", "kind": "chore", "points": 5})
		l := a.do("GET", "/api/items", nil).list()
		if len(l) != 1 || id(l[0]) <= 0 || str(l[0], "title") != "A" || str(l[0], "kind") != "chore" || num(l[0], "points") != 5 || num(l[0], "rank") != 1 {
			t.Fatalf("list %v", l)
		}
	})
	t.Run("rank order", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		a.want(a.do("POST", fmt.Sprintf("/api/items/%d/move", ids["D"]), map[string]any{"rank": 1}), 200, "move")
		a.wantOrder("D", "A", "B", "C")
	})
}

func TestDelete(t *testing.T) {
	del := func(a *api, i int) resp { return a.do("DELETE", fmt.Sprintf("/api/items/%d", i), nil) }
	t.Run("204 and gone from the list", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		if r := del(a, ids["B"]); r.status != 204 {
			t.Fatalf("status %d (%s)", r.status, r.raw)
		}
		a.wantOrder("A", "C", "D")
	})
	t.Run("a new item after it goes to the bottom", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		del(a, ids["A"])
		if m := a.item("E"); num(m, "rank") != 4 {
			t.Fatalf("E: rank %v", m["rank"])
		}
		a.wantOrder("B", "C", "D", "E")
	})
	t.Run("twice is 404", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		del(a, ids["C"])
		wantError(t, del(a, ids["C"]), 404)
	})
	t.Run("an id that is not a number is 404", func(t *testing.T) {
		a := newAPI(t)
		a.abcd()
		wantError(t, a.do("DELETE", "/api/items/abc", nil), 404)
	})
}

func TestMove(t *testing.T) {
	move := func(a *api, i, rank int) resp {
		return a.do("POST", fmt.Sprintf("/api/items/%d/move", i), map[string]any{"rank": rank})
	}
	t.Run("down", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		r := move(a, ids["A"], 3)
		a.want(r, 200, "move")
		if num(r.obj(), "rank") != 3 || id(r.obj()) != ids["A"] {
			t.Fatalf("moved item %s", r.raw)
		}
		a.wantOrder("B", "C", "A", "D")
	})
	t.Run("up", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		a.want(move(a, ids["D"], 2), 200, "move")
		a.wantOrder("A", "D", "B", "C")
	})
	t.Run("one up, as the Up button does", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		a.want(move(a, ids["C"], 2), 200, "move")
		a.wantOrder("A", "C", "B", "D")
		if a.rankOf(ids["B"]) != 3 {
			t.Fatal("B is not at 3")
		}
	})
	t.Run("one after another", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		a.want(move(a, ids["A"], 3), 200, "move A")
		a.want(move(a, ids["D"], 1), 200, "move D")
		a.wantOrder("D", "B", "C", "A")
	})
	for _, rank := range []int{0, 5} {
		t.Run(fmt.Sprintf("rank %d is 422", rank), func(t *testing.T) {
			a := newAPI(t)
			ids := a.abcd()
			wantError(t, move(a, ids["B"], rank), 422)
			a.wantOrder("A", "B", "C", "D")
		})
	}
	t.Run("bad JSON", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		wantError(t, a.do("POST", fmt.Sprintf("/api/items/%d/move", ids["B"]), "rank=1"), 400)
	})
	t.Run("404 for no such item", func(t *testing.T) {
		a := newAPI(t)
		a.abcd()
		wantError(t, move(a, 999, 1), 404)
	})
}

// page gets a file of the page: 200 and its Content-Type are checked.
func (a *api) page(path, ctype string) string {
	a.t.Helper()
	r := a.do("GET", path, nil)
	a.want(r, 200, "GET "+path)
	if !strings.Contains(strings.ToLower(r.ctype), ctype) {
		a.t.Fatalf("GET %s: Content-Type %q, want %s", path, r.ctype, ctype)
	}
	return string(r.raw)
}

// tag matches an HTML start tag of the name whose attributes include all of attrs
// (name=value pairs, in any order, quoted with " or ').
func tag(html, name string, attrs ...string) (int, bool) {
	re := regexp.MustCompile(`(?is)<` + name + `\b[^>]*>`)
	for _, loc := range re.FindAllStringIndex(html, -1) {
		t := html[loc[0]:loc[1]]
		ok := true
		for i := 0; i+1 < len(attrs); i += 2 {
			v := regexp.QuoteMeta(attrs[i+1])
			if !regexp.MustCompile(`(?i)\s` + attrs[i] + `\s*=\s*(["']` + v + `["']|` + v + `[\s>/])`).MatchString(t) {
				ok = false
				break
			}
		}
		if ok {
			return loc[0], true
		}
	}
	return -1, false
}

func TestPage(t *testing.T) {
	html := func(t *testing.T) string {
		return newAPI(t).page("/", "text/html")
	}
	t.Run("GET / is HTML", func(t *testing.T) {
		if !strings.Contains(strings.ToLower(html(t)), "<html") {
			t.Fatal("no <html>")
		}
	})
	t.Run("the style sheet link", func(t *testing.T) {
		h := html(t)
		if _, ok := tag(h, "link", "rel", "stylesheet", "href", "/style.css"); !ok {
			t.Fatalf("no <link rel=\"stylesheet\" href=\"/style.css\"> in %s", h)
		}
	})
	t.Run("the script", func(t *testing.T) {
		h := html(t)
		if _, ok := tag(h, "script", "src", "/app.js"); !ok {
			t.Fatalf("no <script src=\"/app.js\"> in %s", h)
		}
	})
	t.Run("the form new-item", func(t *testing.T) {
		if _, ok := tag(html(t), "form", "id", "new-item"); !ok {
			t.Fatal("no <form id=\"new-item\">")
		}
	})
	// inForm checks that the tag is inside the form new-item.
	inForm := func(t *testing.T, name string, attrs ...string) {
		h := html(t)
		f, ok := tag(h, "form", "id", "new-item")
		if !ok {
			t.Fatal("no <form id=\"new-item\">")
		}
		end := strings.Index(strings.ToLower(h[f:]), "</form>")
		if end < 0 {
			t.Fatal("the form is not closed")
		}
		if _, ok := tag(h[f:f+end], name, attrs...); !ok {
			t.Fatalf("no <%s %v> in the form", name, attrs)
		}
	}
	t.Run("the title input", func(t *testing.T) { inForm(t, "input", "name", "title") })
	t.Run("the kind select", func(t *testing.T) { inForm(t, "select", "name", "kind") })
	t.Run("the kind options", func(t *testing.T) {
		for _, k := range []string{"story", "bug", "chore"} {
			inForm(t, "option", "value", k)
		}
	})
	t.Run("the points input", func(t *testing.T) { inForm(t, "input", "name", "points", "type", "number") })
	t.Run("the submit button", func(t *testing.T) {
		h := html(t)
		f, ok := tag(h, "form", "id", "new-item")
		if !ok {
			t.Fatal("no <form id=\"new-item\">")
		}
		form := h[f:]
		if end := strings.Index(strings.ToLower(form), "</form>"); end >= 0 {
			form = form[:end]
		}
		if _, ok := tag(form, "input", "type", "submit"); ok {
			return
		}
		// a button is a submit button unless its type is button or reset
		for _, b := range regexp.MustCompile(`(?is)<button\b[^>]*>`).FindAllString(form, -1) {
			if !regexp.MustCompile(`(?i)type\s*=\s*["']?(button|reset)`).MatchString(b) {
				return
			}
		}
		t.Fatal("no submit button in the form")
	})
	t.Run("the backlog list", func(t *testing.T) {
		if _, ok := tag(html(t), "ol", "id", "backlog"); !ok {
			t.Fatal("no <ol id=\"backlog\">")
		}
	})
	t.Run("the error line", func(t *testing.T) {
		if _, ok := tag(html(t), "p", "id", "error"); !ok {
			t.Fatal("no <p id=\"error\">")
		}
	})
	t.Run("only / itself", func(t *testing.T) {
		a := newAPI(t)
		if r := a.do("GET", "/nothing-here", nil); r.status != 404 {
			t.Fatalf("GET /nothing-here: %d", r.status)
		}
	})
}

func TestScript(t *testing.T) {
	js := func(t *testing.T) string {
		return newAPI(t).page("/app.js", "javascript")
	}
	for _, c := range []struct{ name, want string }{
		{"uses fetch", "fetch("},
		{"calls /api/items", "/api/items"},
		{"moves with /move", "/move"},
		{"deletes", "DELETE"},
		{"posts", "POST"},
		{"finds the form", "new-item"},
		{"finds the list", "backlog"},
		{"shows the error's message", "message"},
		{"sends JSON", "JSON.stringify"},
		{"keeps the page from reloading", "preventDefault"},
	} {
		t.Run(c.name, func(t *testing.T) {
			if s := js(t); !strings.Contains(s, c.want) {
				t.Fatalf("app.js has no %q", c.want)
			}
		})
	}
	for _, c := range []struct{ name, re string }{
		{"the delete button", `["'\s]delete["'\s]`},
		{"the up button", `["'\s]up["'\s]`},
		{"the down button", `["'\s]down["'\s]`},
		{"the items' data-id", `data-id|dataset\.id`},
	} {
		t.Run(c.name, func(t *testing.T) {
			if !regexp.MustCompile(c.re).MatchString(js(t)) {
				t.Fatalf("app.js has no %s", c.re)
			}
		})
	}
	t.Run("not HTML", func(t *testing.T) {
		if strings.Contains(strings.ToLower(js(t)), "<html") {
			t.Fatal("app.js is a page")
		}
	})
}

func TestStyle(t *testing.T) {
	t.Run("text/css", func(t *testing.T) {
		if s := newAPI(t).page("/style.css", "text/css"); strings.TrimSpace(s) == "" || !strings.Contains(s, "{") {
			t.Fatalf("style.css: %q", s)
		}
	})
}
