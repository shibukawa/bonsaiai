package service

import (
	"errors"
	"testing"
	"time"

	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/clock"
	"example.com/scrum/internal/model"
	"example.com/scrum/internal/store"
)

// start is the time the fixture's clock reads first: a Monday morning.
var start = time.Date(2025, 3, 3, 9, 0, 0, 0, time.UTC)

const time30m = 30 * time.Minute

// fixture is a service with a team of four and one product.
type fixture struct {
	t       *testing.T
	svc     *Service
	store   *store.Memory
	clock   *clock.Fake
	owner   model.User
	master  model.User
	dev     model.User
	viewer  model.User
	product model.Product
}

func newFixture(t *testing.T) *fixture {
	t.Helper()
	f := &fixture{t: t, store: store.NewMemory(), clock: clock.NewFake(start)}
	f.svc = New(f.store, f.clock)
	owner, _, err := f.svc.EnsureOwner("Olivia Owner", "olivia@example.com")
	if err != nil {
		t.Fatal(err)
	}
	f.owner = owner
	f.master = f.user("Sam Master", "sam@example.com", model.RoleScrumMaster)
	f.dev = f.user("Dana Dev", "dana@example.com", model.RoleDeveloper)
	f.viewer = f.user("Vic Viewer", "vic@example.com", model.RoleViewer)
	f.product = must[model.Product](t)(f.svc.CreateProduct(f.owner, ProductInput{Name: "Shop"}))
	return f
}

// must returns a function that fails the test on an error and returns the value otherwise.
func must[T any](t *testing.T) func(T, error) T {
	return func(v T, err error) T {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
}

func (f *fixture) user(name, email string, role model.Role) model.User {
	f.t.Helper()
	return must[model.User](f.t)(f.svc.CreateUser(f.owner, UserInput{Name: name, Email: email, Role: role}))
}

// item adds a story to the product's backlog.
func (f *fixture) item(title string, points int) model.Item {
	f.t.Helper()
	return must[model.Item](f.t)(f.svc.CreateItem(f.owner, f.product.ID, ItemInput{Title: title, Points: points}))
}

// ready adds an estimated story and makes it ready.
func (f *fixture) ready(title string, points int) model.Item {
	f.t.Helper()
	it := f.item(title, points)
	return must[model.Item](f.t)(f.svc.ChangeStatus(f.dev, it.ID, model.StatusReady))
}

// sprint adds a planned sprint of ten days from today.
func (f *fixture) sprint(name string, capacity int) model.Sprint {
	f.t.Helper()
	today := model.DateOf(f.clock.Now())
	return must[model.Sprint](f.t)(f.svc.CreateSprint(f.master, f.product.ID, SprintInput{
		Name: name, Start: today, End: today.AddDays(9), Capacity: capacity,
	}))
}

// plan puts items into a sprint.
func (f *fixture) plan(sp model.Sprint, items ...model.Item) {
	f.t.Helper()
	for _, it := range items {
		must[model.Item](f.t)(f.svc.AddToSprint(f.master, sp.ID, it.ID))
	}
}

// status moves an item through the statuses given, in order.
func (f *fixture) status(it model.Item, statuses ...model.Status) model.Item {
	f.t.Helper()
	for _, st := range statuses {
		it = must[model.Item](f.t)(f.svc.ChangeStatus(f.dev, it.ID, st))
	}
	return it
}

// get returns an item as stored.
func (f *fixture) get(id int64) model.Item {
	f.t.Helper()
	return must[model.Item](f.t)(f.store.Item(id))
}

// order returns the IDs of the product's ranked items, top first, and checks the ranks are
// 1..n.
func (f *fixture) order() []int64 {
	f.t.Helper()
	var ids []int64
	for i, it := range f.svc.ranked(f.product.ID) {
		if it.Rank != i+1 {
			f.t.Fatalf("item %d has rank %d at place %d", it.ID, it.Rank, i+1)
		}
		ids = append(ids, it.ID)
	}
	return ids
}

func wantConflict(t *testing.T, err error) {
	t.Helper()
	if !IsConflict(err) {
		t.Fatalf("err = %v, want a conflict", err)
	}
}

func wantForbidden(t *testing.T, err error) {
	t.Helper()
	if !errors.Is(err, auth.ErrForbidden) {
		t.Fatalf("err = %v, want forbidden", err)
	}
}

func wantInvalid(t *testing.T, err error, field string) {
	t.Helper()
	var ve *model.ValidationError
	if !errors.As(err, &ve) || ve.Field != field {
		t.Fatalf("err = %v, want a validation error of %q", err, field)
	}
}
