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
		if num(m, "sprint_id") != 0 {
			t.Fatalf("sprint_id %v", m["sprint_id"])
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
			if s == "in_progress" && num(a.get(i), "sprint_id") == 0 {
				a.activeWith(i)
			}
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

// sprint makes a planned sprint and returns its id.
func (a *api) sprint(name string, capacity int) int {
	a.t.Helper()
	r := a.do("POST", "/api/sprints", map[string]any{"name": name, "goal": "g", "capacity": capacity})
	a.want(r, 201, "POST /api/sprints")
	return id(r.obj())
}

func (a *api) getSprint(sid int) map[string]any {
	a.t.Helper()
	r := a.do("GET", fmt.Sprintf("/api/sprints/%d", sid), nil)
	a.want(r, 200, "GET sprint")
	return r.obj()
}

func (a *api) add(sid, i int) resp {
	a.t.Helper()
	return a.do("POST", fmt.Sprintf("/api/sprints/%d/items", sid), map[string]any{"item_id": i})
}

func (a *api) mustAdd(sid, i int) {
	a.t.Helper()
	a.want(a.add(sid, i), 200, "add to the sprint")
}

func (a *api) start(sid int) resp {
	a.t.Helper()
	return a.do("POST", fmt.Sprintf("/api/sprints/%d/start", sid), nil)
}

func (a *api) close(sid int) resp {
	a.t.Helper()
	return a.do("POST", fmt.Sprintf("/api/sprints/%d/close", sid), nil)
}

// ready makes a ready story of the points and returns its id.
func (a *api) ready(title string, points int) int {
	a.t.Helper()
	i := id(a.create(map[string]any{"title": title, "points": points}))
	a.want(a.setStatus(i, "ready"), 200, "ready")
	return i
}

// activeWith puts the item into a new sprint and starts it.
func (a *api) activeWith(i int) int {
	a.t.Helper()
	sid := a.sprint("S", 100)
	a.mustAdd(sid, i)
	a.want(a.start(sid), 200, "start")
	return sid
}

// itemIDs is the item_ids of the sprint.
func itemIDs(m map[string]any) []int {
	out := []int{}
	l, _ := m["item_ids"].([]any)
	for _, v := range l {
		f, _ := v.(float64)
		out = append(out, int(f))
	}
	return out
}

func sameInts(a, b []int) bool { return fmt.Sprint(a) == fmt.Sprint(b) }

func TestSprintCreate(t *testing.T) {
	t.Run("201 and the sprint", func(t *testing.T) {
		a := newAPI(t)
		r := a.do("POST", "/api/sprints", map[string]any{"name": "Sprint 1", "goal": "Log in", "capacity": 20})
		a.want(r, 201, "POST")
		m := r.obj()
		if id(m) <= 0 || str(m, "name") != "Sprint 1" || str(m, "goal") != "Log in" || num(m, "capacity") != 20 || str(m, "state") != "planned" {
			t.Fatalf("sprint %s", r.raw)
		}
		if l, ok := m["item_ids"].([]any); !ok || len(l) != 0 {
			t.Fatalf("item_ids %v, want []", m["item_ids"])
		}
		if !strings.HasPrefix(r.ctype, "application/json") {
			t.Fatalf("Content-Type %q", r.ctype)
		}
	})
	t.Run("get", func(t *testing.T) {
		a := newAPI(t)
		a.sprint("S1", 10)
		sid := a.sprint("S2", 15)
		m := a.getSprint(sid)
		if id(m) != sid || str(m, "name") != "S2" || num(m, "capacity") != 15 || str(m, "state") != "planned" {
			t.Fatalf("sprint %v", m)
		}
	})
	t.Run("list in the order created", func(t *testing.T) {
		a := newAPI(t)
		r := a.do("GET", "/api/sprints", nil)
		a.want(r, 200, "GET")
		if l, ok := r.body.([]any); !ok || len(l) != 0 {
			t.Fatalf("no sprints: %s, want []", r.raw)
		}
		for _, n := range []string{"S1", "S2", "S3"} {
			a.sprint(n, 10)
		}
		if got := a.titlesOf("/api/sprints", "name"); strings.Join(got, " ") != "S1 S2 S3" {
			t.Fatalf("sprints %v", got)
		}
	})
	for _, c := range []struct {
		name string
		body any
		code int
	}{
		{"no name", map[string]any{"capacity": 10}, 422},
		{"blank name", map[string]any{"name": "  ", "capacity": 10}, 422},
		{"no capacity", map[string]any{"name": "S"}, 422},
		{"capacity 0", map[string]any{"name": "S", "capacity": 0}, 422},
		{"capacity -5", map[string]any{"name": "S", "capacity": -5}, 422},
		{"bad JSON", `{"name": "S"`, 400},
	} {
		t.Run(c.name+" is refused", func(t *testing.T) {
			a := newAPI(t)
			wantError(t, a.do("POST", "/api/sprints", c.body), c.code)
			if got := a.titlesOf("/api/sprints", "name"); len(got) != 0 {
				t.Fatalf("sprints %v", got)
			}
		})
	}
	t.Run("404 for no such sprint", func(t *testing.T) {
		a := newAPI(t)
		a.sprint("S", 10)
		wantError(t, a.do("GET", "/api/sprints/99", nil), 404)
		wantError(t, a.do("GET", "/api/sprints/x", nil), 404)
	})
}

// titlesOf is the field k of each element of GET path.
func (a *api) titlesOf(path, k string) []string {
	a.t.Helper()
	r := a.do("GET", path, nil)
	a.want(r, 200, "GET "+path)
	out := []string{}
	for _, m := range r.list() {
		out = append(out, str(m, k))
	}
	return out
}

func TestSprintAddItem(t *testing.T) {
	t.Run("a ready item", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		i := a.ready("A", 3)
		r := a.add(sid, i)
		a.want(r, 200, "add")
		if !sameInts(itemIDs(r.obj()), []int{i}) {
			t.Fatalf("sprint %s", r.raw)
		}
		if !sameInts(itemIDs(a.getSprint(sid)), []int{i}) {
			t.Fatal("GET: the item is not in the sprint")
		}
		if m := a.get(i); num(m, "sprint_id") != float64(sid) || str(m, "status") != "ready" {
			t.Fatalf("item %v", m)
		}
	})
	t.Run("in the order added", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 20)
		x, y, z := a.ready("A", 1), a.ready("B", 2), a.ready("C", 3)
		for _, i := range []int{z, x, y} {
			a.mustAdd(sid, i)
		}
		if got := itemIDs(a.getSprint(sid)); !sameInts(got, []int{z, x, y}) {
			t.Fatalf("item_ids %v", got)
		}
	})
	t.Run("the item keeps its rank", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 20)
		a.item("A")
		i := a.ready("B", 2)
		a.item("C")
		a.mustAdd(sid, i)
		a.wantOrder("A", "B", "C")
	})
	t.Run("a new item is 409", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 20)
		i := id(a.create(map[string]any{"title": "A", "points": 2}))
		wantError(t, a.add(sid, i), 409)
		if num(a.get(i), "sprint_id") != 0 || len(itemIDs(a.getSprint(sid))) != 0 {
			t.Fatal("the item went into the sprint")
		}
	})
	t.Run("twice is 409", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 20)
		i := a.ready("A", 2)
		a.mustAdd(sid, i)
		wantError(t, a.add(sid, i), 409)
		if got := itemIDs(a.getSprint(sid)); !sameInts(got, []int{i}) {
			t.Fatalf("item_ids %v", got)
		}
	})
	t.Run("in another sprint is 409", func(t *testing.T) {
		a := newAPI(t)
		s1, s2 := a.sprint("S1", 20), a.sprint("S2", 20)
		i := a.ready("A", 2)
		a.mustAdd(s1, i)
		wantError(t, a.add(s2, i), 409)
		if num(a.get(i), "sprint_id") != float64(s1) {
			t.Fatal("the item moved")
		}
	})
	t.Run("up to the capacity", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		a.mustAdd(sid, a.ready("A", 5))
		a.mustAdd(sid, a.ready("B", 3))
		a.mustAdd(sid, a.ready("C", 2))
	})
	t.Run("past the capacity is 409", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		a.mustAdd(sid, a.ready("A", 8))
		i := a.ready("B", 3)
		wantError(t, a.add(sid, i), 409)
		if len(itemIDs(a.getSprint(sid))) != 1 || num(a.get(i), "sprint_id") != 0 {
			t.Fatal("the item went into the sprint")
		}
	})
	t.Run("an item alone past the capacity is 409", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 5)
		wantError(t, a.add(sid, a.ready("A", 8)), 409)
	})
	t.Run("an unestimated bug fits", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 5)
		a.mustAdd(sid, a.ready("A", 5))
		b := id(a.create(map[string]any{"title": "B", "kind": "bug"}))
		a.want(a.setStatus(b, "ready"), 200, "ready")
		a.mustAdd(sid, b)
	})
	t.Run("into the active sprint", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		a.want(a.start(sid), 200, "start")
		a.mustAdd(sid, a.ready("A", 2))
	})
	t.Run("into a closed sprint is 409", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		a.want(a.start(sid), 200, "start")
		a.want(a.close(sid), 200, "close")
		wantError(t, a.add(sid, a.ready("A", 2)), 409)
	})
	t.Run("no such item is 404", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		wantError(t, a.add(sid, 99), 404)
	})
	t.Run("no such sprint is 404", func(t *testing.T) {
		a := newAPI(t)
		wantError(t, a.add(99, a.ready("A", 2)), 404)
	})
	t.Run("bad JSON", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		wantError(t, a.do("POST", fmt.Sprintf("/api/sprints/%d/items", sid), "{item_id: 1}"), 400)
	})
}

func TestSprintRemoveItem(t *testing.T) {
	remove := func(a *api, sid, i int) resp {
		return a.do("DELETE", fmt.Sprintf("/api/sprints/%d/items/%d", sid, i), nil)
	}
	t.Run("204 and out", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		x, y := a.ready("A", 2), a.ready("B", 3)
		a.mustAdd(sid, x)
		a.mustAdd(sid, y)
		if r := remove(a, sid, x); r.status != 204 {
			t.Fatalf("status %d (%s)", r.status, r.raw)
		}
		if got := itemIDs(a.getSprint(sid)); !sameInts(got, []int{y}) {
			t.Fatalf("item_ids %v", got)
		}
		if m := a.get(x); num(m, "sprint_id") != 0 || str(m, "status") != "ready" {
			t.Fatalf("item %v", m)
		}
	})
	t.Run("frees the capacity", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 5)
		x := a.ready("A", 5)
		a.mustAdd(sid, x)
		y := a.ready("B", 3)
		wantError(t, a.add(sid, y), 409)
		remove(a, sid, x)
		a.mustAdd(sid, y)
	})
	t.Run("in_progress goes back to ready", func(t *testing.T) {
		a := newAPI(t)
		i := a.ready("A", 2)
		sid := a.activeWith(i)
		a.want(a.setStatus(i, "in_progress"), 200, "in_progress")
		if r := remove(a, sid, i); r.status != 204 {
			t.Fatalf("status %d (%s)", r.status, r.raw)
		}
		if m := a.get(i); str(m, "status") != "ready" || num(m, "sprint_id") != 0 {
			t.Fatalf("item %v", m)
		}
	})
	t.Run("done is 409", func(t *testing.T) {
		a := newAPI(t)
		i := a.ready("A", 2)
		sid := a.activeWith(i)
		a.want(a.setStatus(i, "in_progress"), 200, "in_progress")
		a.want(a.setStatus(i, "done"), 200, "done")
		wantError(t, remove(a, sid, i), 409)
		if num(a.get(i), "sprint_id") != float64(sid) {
			t.Fatal("the item left the sprint")
		}
	})
	t.Run("not in this sprint is 404", func(t *testing.T) {
		a := newAPI(t)
		s1, s2 := a.sprint("S1", 10), a.sprint("S2", 10)
		i := a.ready("A", 2)
		a.mustAdd(s1, i)
		wantError(t, remove(a, s2, i), 404)
		wantError(t, remove(a, s1, 99), 404)
	})
	t.Run("deleting the item takes it out", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		x, y := a.ready("A", 2), a.ready("B", 3)
		a.mustAdd(sid, x)
		a.mustAdd(sid, y)
		if r := a.do("DELETE", fmt.Sprintf("/api/items/%d", x), nil); r.status != 204 {
			t.Fatalf("DELETE: %d", r.status)
		}
		if got := itemIDs(a.getSprint(sid)); !sameInts(got, []int{y}) {
			t.Fatalf("item_ids %v", got)
		}
	})
}

func TestSprintStart(t *testing.T) {
	t.Run("active", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		r := a.start(sid)
		a.want(r, 200, "start")
		if str(r.obj(), "state") != "active" || str(a.getSprint(sid), "state") != "active" {
			t.Fatalf("sprint %s", r.raw)
		}
	})
	t.Run("one active at a time", func(t *testing.T) {
		a := newAPI(t)
		s1, s2 := a.sprint("S1", 10), a.sprint("S2", 10)
		a.want(a.start(s1), 200, "start S1")
		wantError(t, a.start(s2), 409)
		if str(a.getSprint(s1), "state") != "active" || str(a.getSprint(s2), "state") != "planned" {
			t.Fatal("the states changed")
		}
	})
	t.Run("an active sprint is 409", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		a.want(a.start(sid), 200, "start")
		wantError(t, a.start(sid), 409)
	})
	t.Run("a closed sprint is 409", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		a.want(a.start(sid), 200, "start")
		a.want(a.close(sid), 200, "close")
		wantError(t, a.start(sid), 409)
		if str(a.getSprint(sid), "state") != "closed" {
			t.Fatal("the state changed")
		}
	})
	t.Run("the next after one closed", func(t *testing.T) {
		a := newAPI(t)
		s1, s2 := a.sprint("S1", 10), a.sprint("S2", 10)
		a.want(a.start(s1), 200, "start S1")
		a.want(a.close(s1), 200, "close S1")
		a.want(a.start(s2), 200, "start S2")
	})
	t.Run("404", func(t *testing.T) {
		a := newAPI(t)
		wantError(t, a.start(5), 404)
	})
}

func TestSprintClose(t *testing.T) {
	t.Run("closed", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		a.want(a.start(sid), 200, "start")
		r := a.close(sid)
		a.want(r, 200, "close")
		if str(r.obj(), "state") != "closed" || str(a.getSprint(sid), "state") != "closed" {
			t.Fatalf("sprint %s", r.raw)
		}
	})
	t.Run("a planned sprint is 409", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		wantError(t, a.close(sid), 409)
		if str(a.getSprint(sid), "state") != "planned" {
			t.Fatal("the state changed")
		}
	})
	t.Run("twice is 409", func(t *testing.T) {
		a := newAPI(t)
		sid := a.sprint("S", 10)
		a.want(a.start(sid), 200, "start")
		a.want(a.close(sid), 200, "close")
		wantError(t, a.close(sid), 409)
	})
	t.Run("404", func(t *testing.T) {
		a := newAPI(t)
		wantError(t, a.close(5), 404)
	})
	// abcdSprint makes A B C D (ready, 2 points each) and an active sprint of D then B,
	// B in progress.
	abcdSprint := func(a *api) (int, map[string]int) {
		ids := map[string]int{}
		for _, n := range []string{"A", "B", "C", "D"} {
			ids[n] = a.ready(n, 2)
		}
		sid := a.sprint("S", 10)
		a.mustAdd(sid, ids["D"])
		a.mustAdd(sid, ids["B"])
		a.want(a.start(sid), 200, "start")
		a.want(a.setStatus(ids["B"], "in_progress"), 200, "in_progress")
		return sid, ids
	}
	t.Run("unfinished items go to the top in their order", func(t *testing.T) {
		a := newAPI(t)
		sid, _ := abcdSprint(a)
		a.want(a.close(sid), 200, "close")
		a.wantOrder("B", "D", "A", "C")
	})
	t.Run("unfinished items are ready and out of the sprint", func(t *testing.T) {
		a := newAPI(t)
		sid, ids := abcdSprint(a)
		a.want(a.close(sid), 200, "close")
		for _, n := range []string{"B", "D"} {
			if m := a.get(ids[n]); str(m, "status") != "ready" || num(m, "sprint_id") != 0 {
				t.Fatalf("%s: %v", n, m)
			}
		}
		if got := itemIDs(a.getSprint(sid)); len(got) != 0 {
			t.Fatalf("item_ids %v", got)
		}
	})
	t.Run("done items stay", func(t *testing.T) {
		a := newAPI(t)
		sid, ids := abcdSprint(a)
		a.want(a.setStatus(ids["B"], "done"), 200, "done")
		r := a.close(sid)
		a.want(r, 200, "close")
		if m := a.get(ids["B"]); str(m, "status") != "done" || num(m, "sprint_id") != float64(sid) {
			t.Fatalf("B: %v", m)
		}
		if got := itemIDs(a.getSprint(sid)); !sameInts(got, []int{ids["B"]}) {
			t.Fatalf("item_ids %v", got)
		}
		a.wantOrder("D", "A", "B", "C")
	})
	t.Run("no active sprint after", func(t *testing.T) {
		a := newAPI(t)
		sid, ids := abcdSprint(a)
		a.want(a.close(sid), 200, "close")
		wantError(t, a.setStatus(ids["B"], "in_progress"), 409)
	})
	t.Run("an item back can go into the next sprint", func(t *testing.T) {
		a := newAPI(t)
		sid, ids := abcdSprint(a)
		a.want(a.close(sid), 200, "close")
		next := a.sprint("S2", 10)
		a.mustAdd(next, ids["B"])
		a.want(a.start(next), 200, "start")
		a.want(a.setStatus(ids["B"], "in_progress"), 200, "in_progress")
	})
}

func TestSprintStatusRule(t *testing.T) {
	t.Run("ready to in_progress outside a sprint is 409", func(t *testing.T) {
		a := newAPI(t)
		a.want(a.start(a.sprint("S", 10)), 200, "start")
		i := a.ready("A", 2)
		wantError(t, a.setStatus(i, "in_progress"), 409)
		if str(a.get(i), "status") != "ready" {
			t.Fatal("the status changed")
		}
	})
	t.Run("in a planned sprint is 409", func(t *testing.T) {
		a := newAPI(t)
		i := a.ready("A", 2)
		a.mustAdd(a.sprint("S", 10), i)
		wantError(t, a.setStatus(i, "in_progress"), 409)
	})
	t.Run("in a planned sprint while another is active is 409", func(t *testing.T) {
		a := newAPI(t)
		a.want(a.start(a.sprint("S1", 10)), 200, "start")
		i := a.ready("A", 2)
		a.mustAdd(a.sprint("S2", 10), i)
		wantError(t, a.setStatus(i, "in_progress"), 409)
	})
	t.Run("in the active sprint", func(t *testing.T) {
		a := newAPI(t)
		i := a.ready("A", 2)
		a.activeWith(i)
		r := a.setStatus(i, "in_progress")
		a.want(r, 200, "in_progress")
		if str(r.obj(), "status") != "in_progress" {
			t.Fatalf("item %s", r.raw)
		}
	})
	t.Run("reopened in the active sprint", func(t *testing.T) {
		a := newAPI(t)
		i := a.ready("A", 2)
		a.activeWith(i)
		for _, s := range []string{"in_progress", "done", "in_progress"} {
			a.want(a.setStatus(i, s), 200, s)
		}
	})
	t.Run("reopened after its sprint closed is 409", func(t *testing.T) {
		a := newAPI(t)
		i := a.ready("A", 2)
		sid := a.activeWith(i)
		a.want(a.setStatus(i, "in_progress"), 200, "in_progress")
		a.want(a.setStatus(i, "done"), 200, "done")
		a.want(a.close(sid), 200, "close")
		a.want(a.start(a.sprint("S2", 10)), 200, "start")
		wantError(t, a.setStatus(i, "done"), 409)
		wantError(t, a.setStatus(i, "in_progress"), 409)
	})
}

// closedSprint runs a sprint in which items of the points are done (and one of 1 point is
// not) and closes it.
func (a *api) closedSprint(done ...int) {
	a.t.Helper()
	sid := a.sprint("S", 100)
	var ids []int
	for _, p := range done {
		i := a.ready("x", p)
		a.mustAdd(sid, i)
		ids = append(ids, i)
	}
	a.mustAdd(sid, a.ready("left", 1))
	a.want(a.start(sid), 200, "start")
	for _, i := range ids {
		a.want(a.setStatus(i, "in_progress"), 200, "in_progress")
		a.want(a.setStatus(i, "done"), 200, "done")
	}
	a.want(a.close(sid), 200, "close")
}

func TestVelocity(t *testing.T) {
	velocity := func(a *api, q string) (float64, float64) {
		a.t.Helper()
		r := a.do("GET", "/api/velocity"+q, nil)
		a.want(r, 200, "GET /api/velocity"+q)
		m := r.obj()
		v, ok := m["velocity"].(float64)
		if !ok {
			a.t.Fatalf("body %s: no number velocity", r.raw)
		}
		return v, num(m, "sprints")
	}
	near := func(a, b float64) bool { return a-b < 1e-6 && b-a < 1e-6 }
	t.Run("no sprints closed", func(t *testing.T) {
		a := newAPI(t)
		a.want(a.start(a.sprint("S", 10)), 200, "start")
		if v, k := velocity(a, "?sprints=3"); v != 0 || k != 0 {
			t.Fatalf("velocity %v, sprints %v", v, k)
		}
	})
	t.Run("one sprint", func(t *testing.T) {
		a := newAPI(t)
		a.closedSprint(3, 5)
		if v, k := velocity(a, "?sprints=1"); v != 8 || k != 1 {
			t.Fatalf("velocity %v, sprints %v", v, k)
		}
	})
	t.Run("mean of the last N", func(t *testing.T) {
		a := newAPI(t)
		a.closedSprint(21)
		a.closedSprint(3)
		a.closedSprint(8)
		a.closedSprint(5)
		if v, k := velocity(a, "?sprints=2"); !near(v, 6.5) || k != 2 {
			t.Fatalf("N=2: velocity %v, sprints %v", v, k)
		}
		if v, k := velocity(a, "?sprints=3"); !near(v, 16.0/3) || k != 3 {
			t.Fatalf("N=3: velocity %v, sprints %v", v, k)
		}
		if v, k := velocity(a, "?sprints=4"); !near(v, 37.0/4) || k != 4 {
			t.Fatalf("N=4: velocity %v, sprints %v", v, k)
		}
	})
	t.Run("N is 3 by default", func(t *testing.T) {
		a := newAPI(t)
		a.closedSprint(21)
		a.closedSprint(3)
		a.closedSprint(8)
		a.closedSprint(5)
		if v, k := velocity(a, ""); !near(v, 16.0/3) || k != 3 {
			t.Fatalf("velocity %v, sprints %v", v, k)
		}
	})
	t.Run("fewer closed than N", func(t *testing.T) {
		a := newAPI(t)
		a.closedSprint(2)
		a.closedSprint(5)
		if v, k := velocity(a, "?sprints=10"); !near(v, 3.5) || k != 2 {
			t.Fatalf("velocity %v, sprints %v", v, k)
		}
	})
	t.Run("a sprint with nothing done counts", func(t *testing.T) {
		a := newAPI(t)
		a.closedSprint(8)
		a.closedSprint()
		if v, k := velocity(a, "?sprints=2"); !near(v, 4) || k != 2 {
			t.Fatalf("velocity %v, sprints %v", v, k)
		}
	})
	t.Run("the active sprint does not count", func(t *testing.T) {
		a := newAPI(t)
		a.closedSprint(8)
		i := a.ready("A", 13)
		a.activeWith(i)
		a.want(a.setStatus(i, "in_progress"), 200, "in_progress")
		a.want(a.setStatus(i, "done"), 200, "done")
		if v, k := velocity(a, "?sprints=3"); !near(v, 8) || k != 1 {
			t.Fatalf("velocity %v, sprints %v", v, k)
		}
	})
	for _, q := range []string{"0", "-2", "abc"} {
		t.Run("N="+q+" is 422", func(t *testing.T) {
			a := newAPI(t)
			wantError(t, a.do("GET", "/api/velocity?sprints="+q, nil), 422)
		})
	}
}
