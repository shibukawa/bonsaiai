package api

import (
	"fmt"
	"net/http"
	"testing"

	"example.com/scrum/internal/model"
)

func TestTasks(t *testing.T) {
	ts := newTestServer(t)
	shop := ts.product("Shop")
	it := ts.item(shop.ID, map[string]any{"title": "Cart", "points": 3})
	path := fmt.Sprintf("/api/items/%d/tasks", it.ID)

	rec := ts.as(dev, "POST", path, map[string]any{"title": "Handler", "remaining": 4})
	wantStatus(t, rec, http.StatusCreated)
	task := decodeAs[model.Task](t, rec)
	if task.ItemID != it.ID || task.Remaining != 4 || task.Done {
		t.Fatalf("created %+v", task)
	}
	ts.as(dev, "POST", path, map[string]any{"title": "Page", "remaining": 2})

	taskPath := fmt.Sprintf("/api/tasks/%d", task.ID)
	rec = ts.as(dev, "PATCH", taskPath, map[string]any{"done": true})
	wantStatus(t, rec, http.StatusOK)
	if got := decodeAs[model.Task](t, rec); !got.Done || got.Remaining != 0 {
		t.Fatalf("patched %+v", got)
	}

	rec = ts.as(viewer, "GET", path, nil)
	wantStatus(t, rec, http.StatusOK)
	if tasks := decodeAs[tasksResponse](t, rec).Tasks; len(tasks) != 2 {
		t.Fatalf("tasks = %+v", tasks)
	}

	wantStatus(t, ts.as(dev, "DELETE", taskPath, nil), http.StatusNoContent)
	wantError(t, ts.as(dev, "DELETE", taskPath, nil), http.StatusNotFound, codeNotFound)
	wantError(t, ts.as(dev, "POST", path, map[string]any{"title": "", "remaining": 1}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(dev, "POST", path, map[string]any{"title": "x", "remaining": -1}), http.StatusUnprocessableEntity, codeInvalid)
	wantError(t, ts.as(viewer, "POST", path, map[string]any{"title": "x"}), http.StatusForbidden, codeForbidden)
	wantError(t, ts.as(viewer, "GET", "/api/items/999/tasks", nil), http.StatusNotFound, codeNotFound)
}
