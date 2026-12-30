package scrum_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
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

func (a *api) get(i int) map[string]any {
	a.t.Helper()
	r := a.do("GET", fmt.Sprintf("/api/items/%d", i), nil)
	a.want(r, 200, "GET item")
	return r.obj()
}

func (a *api) setStatus(i int, s string) resp {
	a.t.Helper()
	return a.do("POST", fmt.Sprintf("/api/items/%d/status", i), map[string]any{"status": s})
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

func TestCreate(t *testing.T) {
	t.Run("201 and the item", func(t *testing.T) {
		a := newAPI(t)
		r := a.do("POST", "/api/items", map[string]any{"title": "Log in", "description": "with email", "kind": "bug", "points": 3})
		a.want(r, 201, "POST")
		m := r.obj()
		if str(m, "title") != "Log in" || str(m, "description") != "with email" || str(m, "kind") != "bug" || num(m, "points") != 3 {
			t.Fatalf("item %s", r.raw)
		}
		if id(m) <= 0 {
			t.Fatalf("id %v", m["id"])
		}
	})
	t.Run("JSON content type", func(t *testing.T) {
		a := newAPI(t)
		r := a.do("POST", "/api/items", map[string]any{"title": "x"})
		if !strings.HasPrefix(r.ctype, "application/json") {
			t.Fatalf("Content-Type %q", r.ctype)
		}
	})
	t.Run("defaults", func(t *testing.T) {
		a := newAPI(t)
		m := a.item("Log in")
		if str(m, "kind") != "story" || str(m, "status") != "new" || num(m, "points") != 0 || num(m, "rank") != 1 {
			t.Fatalf("item %v", m)
		}
		if d, ok := m["description"].(string); !ok || d != "" {
			t.Fatalf("description %v", m["description"])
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
	t.Run("every allowed estimate", func(t *testing.T) {
		a := newAPI(t)
		for _, p := range []int{0, 1, 2, 3, 5, 8, 13, 21} {
			if m := a.create(map[string]any{"title": "x", "points": p}); num(m, "points") != float64(p) {
				t.Fatalf("points %d: %v", p, m["points"])
			}
		}
	})
	t.Run("every kind", func(t *testing.T) {
		a := newAPI(t)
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
}

func TestCreateInvalid(t *testing.T) {
	for _, c := range []struct {
		name string
		body any
		code int
	}{
		{"no title", map[string]any{"description": "x"}, 422},
		{"empty title", map[string]any{"title": ""}, 422},
		{"blank title", map[string]any{"title": "   "}, 422},
		{"unknown kind", map[string]any{"title": "x", "kind": "epic"}, 422},
		{"points 4", map[string]any{"title": "x", "points": 4}, 422},
		{"points -1", map[string]any{"title": "x", "points": -1}, 422},
		{"points 34", map[string]any{"title": "x", "points": 34}, 422},
		{"bad JSON", `{"title": `, 400},
	} {
		t.Run(c.name, func(t *testing.T) {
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
		name, code string
		call       func(a *api) resp
	}{
		{"bad_request", "bad_request", func(a *api) resp { return a.do("POST", "/api/items", "{") }},
		{"not_found", "not_found", func(a *api) resp { return a.do("GET", "/api/items/999", nil) }},
		{"conflict", "conflict", func(a *api) resp { return a.setStatus(id(a.item("x")), "done") }},
		{"invalid", "invalid", func(a *api) resp { return a.do("POST", "/api/items", map[string]any{"title": ""}) }},
	} {
		t.Run(c.name, func(t *testing.T) {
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

func TestGet(t *testing.T) {
	t.Run("the item", func(t *testing.T) {
		a := newAPI(t)
		a.item("A")
		b := a.create(map[string]any{"title": "B", "kind": "chore", "points": 5})
		m := a.get(id(b))
		if id(m) != id(b) || str(m, "title") != "B" || str(m, "kind") != "chore" || num(m, "points") != 5 || num(m, "rank") != 2 || str(m, "status") != "new" {
			t.Fatalf("item %v", m)
		}
	})
	t.Run("404 for no such item", func(t *testing.T) {
		a := newAPI(t)
		a.item("A")
		wantError(t, a.do("GET", "/api/items/999", nil), 404)
	})
	t.Run("404 for an id that is not a number", func(t *testing.T) {
		a := newAPI(t)
		a.item("A")
		wantError(t, a.do("GET", "/api/items/abc", nil), 404)
	})
}

func TestList(t *testing.T) {
	t.Run("empty is []", func(t *testing.T) {
		a := newAPI(t)
		r := a.do("GET", "/api/items", nil)
		a.want(r, 200, "GET")
		if a, ok := r.body.([]any); !ok || len(a) != 0 {
			t.Fatalf("body %s, want []", r.raw)
		}
	})
	t.Run("rank order", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		a.want(a.do("POST", fmt.Sprintf("/api/items/%d/move", ids["C"]), map[string]any{"rank": 1}), 200, "move")
		a.wantOrder("C", "A", "B", "D")
	})
	t.Run("the fields", func(t *testing.T) {
		a := newAPI(t)
		a.create(map[string]any{"title": "A", "description": "d", "kind": "bug", "points": 2})
		r := a.do("GET", "/api/items", nil)
		l := r.list()
		if len(l) != 1 {
			t.Fatalf("list %s", r.raw)
		}
		m := l[0]
		if id(m) <= 0 || str(m, "title") != "A" || str(m, "description") != "d" || str(m, "kind") != "bug" || num(m, "points") != 2 || str(m, "status") != "new" || num(m, "rank") != 1 {
			t.Fatalf("item %v", m)
		}
	})
	t.Run("status filter", func(t *testing.T) {
		a := newAPI(t)
		ids := map[string]int{}
		for _, n := range []string{"A", "B", "C", "D"} {
			ids[n] = id(a.create(map[string]any{"title": n, "points": 1}))
		}
		a.want(a.setStatus(ids["D"], "ready"), 200, "D ready")
		a.want(a.setStatus(ids["B"], "ready"), 200, "B ready")
		if got := a.titles("/api/items?status=ready"); strings.Join(got, " ") != "B D" {
			t.Fatalf("ready: %v", got)
		}
		if got := a.titles("/api/items?status=new"); strings.Join(got, " ") != "A C" {
			t.Fatalf("new: %v", got)
		}
		if got := a.titles("/api/items?status=done"); len(got) != 0 {
			t.Fatalf("done: %v", got)
		}
	})
	t.Run("unknown status filter is 422", func(t *testing.T) {
		a := newAPI(t)
		a.item("A")
		wantError(t, a.do("GET", "/api/items?status=finished", nil), 422)
	})
}

func TestPatch(t *testing.T) {
	patch := func(a *api, i int, body any) resp {
		return a.do("PATCH", fmt.Sprintf("/api/items/%d", i), body)
	}
	for _, c := range []struct {
		field string
		value any
	}{
		{"title", "New title"},
		{"description", "More text"},
		{"kind", "chore"},
		{"points", 8},
	} {
		t.Run("changes "+c.field, func(t *testing.T) {
			a := newAPI(t)
			i := id(a.create(map[string]any{"title": "A", "description": "d", "kind": "bug", "points": 2}))
			r := patch(a, i, map[string]any{c.field: c.value})
			a.want(r, 200, "PATCH")
			for _, m := range []map[string]any{r.obj(), a.get(i)} {
				if fmt.Sprint(m[c.field]) != fmt.Sprint(c.value) {
					t.Fatalf("%s: %v, want %v", c.field, m[c.field], c.value)
				}
			}
		})
	}
	t.Run("keeps the fields not in the body", func(t *testing.T) {
		a := newAPI(t)
		a.item("first")
		i := id(a.create(map[string]any{"title": "A", "description": "d", "kind": "bug", "points": 2}))
		a.want(patch(a, i, map[string]any{"points": 3}), 200, "PATCH")
		m := a.get(i)
		if str(m, "title") != "A" || str(m, "description") != "d" || str(m, "kind") != "bug" || num(m, "points") != 3 || str(m, "status") != "new" || num(m, "rank") != 2 {
			t.Fatalf("item %v", m)
		}
	})
	for _, c := range []struct {
		name string
		body any
		code int
	}{
		{"empty title", map[string]any{"title": ""}, 422},
		{"unknown kind", map[string]any{"kind": "epic"}, 422},
		{"points 7", map[string]any{"points": 7}, 422},
		{"bad JSON", `{"points": 3`, 400},
	} {
		t.Run(c.name+" is refused", func(t *testing.T) {
			a := newAPI(t)
			i := id(a.create(map[string]any{"title": "A", "kind": "bug", "points": 2}))
			wantError(t, patch(a, i, c.body), c.code)
			m := a.get(i)
			if str(m, "title") != "A" || str(m, "kind") != "bug" || num(m, "points") != 2 {
				t.Fatalf("the item changed: %v", m)
			}
		})
	}
	t.Run("404 for no such item", func(t *testing.T) {
		a := newAPI(t)
		wantError(t, patch(a, 42, map[string]any{"title": "x"}), 404)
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
		r := move(a, ids["D"], 2)
		a.want(r, 200, "move")
		if num(r.obj(), "rank") != 2 {
			t.Fatalf("moved item %s", r.raw)
		}
		a.wantOrder("A", "D", "B", "C")
	})
	t.Run("to the top", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		a.want(move(a, ids["C"], 1), 200, "move")
		a.wantOrder("C", "A", "B", "D")
	})
	t.Run("to the bottom", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		a.want(move(a, ids["B"], 4), 200, "move")
		a.wantOrder("A", "C", "D", "B")
	})
	t.Run("to its own rank", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		a.want(move(a, ids["B"], 2), 200, "move")
		a.wantOrder("A", "B", "C", "D")
	})
	t.Run("one after another", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		a.want(move(a, ids["A"], 3), 200, "move A")
		a.want(move(a, ids["D"], 1), 200, "move D")
		a.wantOrder("D", "B", "C", "A")
		if m := a.get(ids["C"]); num(m, "rank") != 3 {
			t.Fatalf("C: rank %v", m["rank"])
		}
	})
	for _, rank := range []int{0, 5, -1} {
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

func TestStatus(t *testing.T) {
	// walk makes an item and takes it through the statuses, each change expected to succeed.
	walk := func(a *api, body map[string]any, through ...string) int {
		a.t.Helper()
		i := id(a.create(body))
		for _, s := range through {
			r := a.setStatus(i, s)
			a.want(r, 200, "status "+s)
			if str(r.obj(), "status") != s {
				a.t.Fatalf("status %s: item %s", s, r.raw)
			}
		}
		return i
	}
	est := map[string]any{"title": "x", "points": 3}
	t.Run("estimated story new to ready", func(t *testing.T) {
		a := newAPI(t)
		i := walk(a, est, "ready")
		if str(a.get(i), "status") != "ready" {
			t.Fatal("not ready")
		}
	})
	t.Run("story without points cannot be ready", func(t *testing.T) {
		a := newAPI(t)
		i := id(a.item("x"))
		wantError(t, a.setStatus(i, "ready"), 409)
		if str(a.get(i), "status") != "new" {
			t.Fatal("the status changed")
		}
	})
	t.Run("story ready once estimated", func(t *testing.T) {
		a := newAPI(t)
		i := id(a.item("x"))
		a.want(a.do("PATCH", fmt.Sprintf("/api/items/%d", i), map[string]any{"points": 5}), 200, "PATCH")
		a.want(a.setStatus(i, "ready"), 200, "ready")
	})
	t.Run("bug without points can be ready", func(t *testing.T) {
		a := newAPI(t)
		walk(a, map[string]any{"title": "x", "kind": "bug"}, "ready")
	})
	t.Run("chore without points can be ready", func(t *testing.T) {
		a := newAPI(t)
		walk(a, map[string]any{"title": "x", "kind": "chore"}, "ready")
	})
	t.Run("ready to in_progress", func(t *testing.T) {
		a := newAPI(t)
		walk(a, est, "ready", "in_progress")
	})
	t.Run("in_progress to done", func(t *testing.T) {
		a := newAPI(t)
		i := walk(a, est, "ready", "in_progress", "done")
		if str(a.get(i), "status") != "done" {
			t.Fatal("not done")
		}
	})
	t.Run("done reopened", func(t *testing.T) {
		a := newAPI(t)
		walk(a, est, "ready", "in_progress", "done", "in_progress", "done")
	})
	for _, c := range []struct {
		from []string
		to   string
	}{
		{nil, "in_progress"},
		{nil, "done"},
		{nil, "new"},
		{[]string{"ready"}, "done"},
		{[]string{"ready"}, "new"},
		{[]string{"ready"}, "ready"},
		{[]string{"ready", "in_progress"}, "ready"},
		{[]string{"ready", "in_progress", "done"}, "ready"},
		{[]string{"ready", "in_progress", "done"}, "new"},
	} {
		from := "new"
		if len(c.from) > 0 {
			from = c.from[len(c.from)-1]
		}
		t.Run(fmt.Sprintf("%s to %s is 409", from, c.to), func(t *testing.T) {
			a := newAPI(t)
			i := walk(a, est, c.from...)
			wantError(t, a.setStatus(i, c.to), 409)
			if str(a.get(i), "status") != from {
				t.Fatal("the status changed")
			}
		})
	}
	t.Run("unknown status is 422", func(t *testing.T) {
		a := newAPI(t)
		i := walk(a, est)
		wantError(t, a.setStatus(i, "finished"), 422)
	})
	t.Run("bad JSON", func(t *testing.T) {
		a := newAPI(t)
		i := walk(a, est)
		wantError(t, a.do("POST", fmt.Sprintf("/api/items/%d/status", i), "ready"), 400)
	})
	t.Run("404 for no such item", func(t *testing.T) {
		a := newAPI(t)
		wantError(t, a.setStatus(7, "ready"), 404)
	})
	t.Run("keeps the rank", func(t *testing.T) {
		a := newAPI(t)
		a.item("A")
		i := walk(a, est, "ready", "in_progress")
		if num(a.get(i), "rank") != 2 {
			t.Fatal("the rank changed")
		}
	})
}

func TestDelete(t *testing.T) {
	del := func(a *api, i int) resp { return a.do("DELETE", fmt.Sprintf("/api/items/%d", i), nil) }
	t.Run("204", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		r := del(a, ids["B"])
		if r.status != 204 {
			t.Fatalf("status %d", r.status)
		}
	})
	t.Run("gone", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		del(a, ids["B"])
		wantError(t, a.do("GET", fmt.Sprintf("/api/items/%d", ids["B"]), nil), 404)
	})
	t.Run("leaves the ranking", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		del(a, ids["B"])
		a.wantOrder("A", "C", "D")
		if m := a.get(ids["D"]); num(m, "rank") != 3 {
			t.Fatalf("D: rank %v", m["rank"])
		}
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
	t.Run("ids are not reused", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		del(a, ids["D"])
		if i := id(a.item("E")); i == ids["D"] {
			t.Fatalf("E has the id %d of D", i)
		}
	})
	t.Run("twice is 404", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		del(a, ids["C"])
		wantError(t, del(a, ids["C"]), 404)
	})
	t.Run("then move", func(t *testing.T) {
		a := newAPI(t)
		ids := a.abcd()
		del(a, ids["A"])
		wantError(t, a.do("POST", fmt.Sprintf("/api/items/%d/move", ids["B"]), map[string]any{"rank": 4}), 422)
		a.want(a.do("POST", fmt.Sprintf("/api/items/%d/move", ids["B"]), map[string]any{"rank": 3}), 200, "move")
		a.wantOrder("C", "D", "B")
	})
}
