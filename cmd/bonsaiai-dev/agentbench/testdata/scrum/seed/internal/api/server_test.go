package api

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/clock"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/service"
	"example.com/scrum/internal/store"
)

var start = time.Date(2025, 3, 3, 9, 0, 0, 0, time.UTC)

// sessionTTL outlasts the weeks some tests let pass between requests.
const sessionTTL = 365 * 24 * time.Hour

// testServer is a server with a team of four, each logged in.
type testServer struct {
	t       *testing.T
	srv     *Server
	clock   *clock.Fake
	users   map[model.Role]model.User
	tokens  map[model.Role]string
	changes int // calls of OnChange
}

func newTestServer(t *testing.T) *testServer {
	t.Helper()
	ts := &testServer{
		t:      t,
		clock:  clock.NewFake(start),
		users:  map[model.Role]model.User{},
		tokens: map[model.Role]string{},
	}
	svc := service.New(store.NewMemory(), ts.clock)
	owner, _, err := svc.EnsureOwner("Olivia Owner", "olivia@example.com")
	if err != nil {
		t.Fatal(err)
	}
	ts.users[model.RoleProductOwner] = owner
	for _, u := range []service.UserInput{
		{Name: "Sam Master", Email: "sam@example.com", Role: model.RoleScrumMaster},
		{Name: "Dana Dev", Email: "dana@example.com", Role: model.RoleDeveloper},
		{Name: "Vic Viewer", Email: "vic@example.com", Role: model.RoleViewer},
	} {
		created, err := svc.CreateUser(owner, u)
		if err != nil {
			t.Fatal(err)
		}
		ts.users[u.Role] = created
	}
	ts.srv = New(Config{
		Service:  svc,
		Sessions: auth.NewSessions(ts.clock, sessionTTL),
		OnChange: func() { ts.changes++ },
	})
	for role, u := range ts.users {
		rec := ts.do("", "POST", "/api/login", map[string]string{"email": u.Email})
		wantStatus(t, rec, http.StatusOK)
		ts.tokens[role] = decodeAs[loginResponse](t, rec).Token
	}
	ts.changes = 0
	return ts
}

// do sends a request with a token ("" for none) and a body (nil for none; a string is sent
// as it is, anything else as JSON).
func (ts *testServer) do(token, method, path string, body any) *httptest.ResponseRecorder {
	ts.t.Helper()
	var buf bytes.Buffer
	switch b := body.(type) {
	case nil:
	case string:
		buf.WriteString(b)
	default:
		if err := json.NewEncoder(&buf).Encode(b); err != nil {
			ts.t.Fatal(err)
		}
	}
	req := httptest.NewRequest(method, path, &buf)
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	rec := httptest.NewRecorder()
	ts.srv.ServeHTTP(rec, req)
	return rec
}

// as sends a request as the user with the role.
func (ts *testServer) as(role model.Role, method, path string, body any) *httptest.ResponseRecorder {
	ts.t.Helper()
	return ts.do(ts.tokens[role], method, path, body)
}

const (
	owner  = model.RoleProductOwner
	master = model.RoleScrumMaster
	dev    = model.RoleDeveloper
	viewer = model.RoleViewer
)

func decodeAs[T any](t *testing.T, rec *httptest.ResponseRecorder) T {
	t.Helper()
	var v T
	if err := json.Unmarshal(rec.Body.Bytes(), &v); err != nil {
		t.Fatalf("decode %s: %v", rec.Body, err)
	}
	return v
}

func wantStatus(t *testing.T, rec *httptest.ResponseRecorder, status int) {
	t.Helper()
	if rec.Code != status {
		t.Fatalf("status %d, want %d; body %s", rec.Code, status, rec.Body)
	}
}

// wantError checks a response is an error with the status and code.
func wantError(t *testing.T, rec *httptest.ResponseRecorder, status int, code string) errorDetail {
	t.Helper()
	wantStatus(t, rec, status)
	body := decodeAs[errorBody](t, rec)
	if body.Error.Code != code || body.Error.Message == "" {
		t.Fatalf("error %+v, want code %q and a message", body.Error, code)
	}
	return body.Error
}

// product creates a product and returns it.
func (ts *testServer) product(name string) model.Product {
	ts.t.Helper()
	rec := ts.as(owner, "POST", "/api/products", map[string]any{"name": name})
	wantStatus(ts.t, rec, http.StatusCreated)
	return decodeAs[model.Product](ts.t, rec)
}

// item creates an item in a product and returns it.
func (ts *testServer) item(productID int64, fields map[string]any) model.Item {
	ts.t.Helper()
	rec := ts.as(owner, "POST", fmt.Sprintf("/api/products/%d/items", productID), fields)
	wantStatus(ts.t, rec, http.StatusCreated)
	return decodeAs[model.Item](ts.t, rec)
}

// readyItem creates an estimated story and makes it ready.
func (ts *testServer) readyItem(productID int64, title string, points int) model.Item {
	ts.t.Helper()
	it := ts.item(productID, map[string]any{"title": title, "points": points})
	return ts.setStatus(it.ID, model.StatusReady)
}

// setStatus changes an item's status as a developer.
func (ts *testServer) setStatus(id int64, status model.Status) model.Item {
	ts.t.Helper()
	rec := ts.as(dev, "POST", fmt.Sprintf("/api/items/%d/status", id), map[string]any{"status": status})
	wantStatus(ts.t, rec, http.StatusOK)
	return decodeAs[model.Item](ts.t, rec)
}

// sprint creates a sprint of ten days from today.
func (ts *testServer) sprint(productID int64, name string, capacity int) model.Sprint {
	ts.t.Helper()
	today := model.DateOf(ts.clock.Now())
	rec := ts.as(master, "POST", fmt.Sprintf("/api/products/%d/sprints", productID), map[string]any{
		"name": name, "start": today.String(), "end": today.AddDays(9).String(), "capacity": capacity,
	})
	wantStatus(ts.t, rec, http.StatusCreated)
	return decodeAs[model.Sprint](ts.t, rec)
}

// plan puts an item into a sprint.
func (ts *testServer) plan(sprintID, itemID int64) {
	ts.t.Helper()
	rec := ts.as(master, "POST", fmt.Sprintf("/api/sprints/%d/items", sprintID), map[string]any{"item_id": itemID})
	wantStatus(ts.t, rec, http.StatusOK)
}

// sprintAction starts or closes a sprint.
func (ts *testServer) sprintAction(sprintID int64, action string) sprintView {
	ts.t.Helper()
	rec := ts.as(master, "POST", fmt.Sprintf("/api/sprints/%d/%s", sprintID, action), nil)
	wantStatus(ts.t, rec, http.StatusOK)
	return decodeAs[sprintView](ts.t, rec)
}

// backlog returns the IDs of a product's backlog, in the order listed.
func (ts *testServer) backlog(productID int64) []int64 {
	ts.t.Helper()
	rec := ts.as(viewer, "GET", fmt.Sprintf("/api/products/%d/items", productID), nil)
	wantStatus(ts.t, rec, http.StatusOK)
	var ids []int64
	for _, it := range decodeAs[itemsResponse](ts.t, rec).Items {
		ids = append(ids, it.ID)
	}
	return ids
}
