package scrum

import (
	"net/http"
	"slices"
	"strconv"
	"strings"
)

// Sprint is a sprint.
type Sprint struct {
	ID       int    `json:"id"`
	Name     string `json:"name"`
	Goal     string `json:"goal"`
	Capacity int    `json:"capacity"`
	State    string `json:"state"`
	ItemIDs  []int  `json:"item_ids"`

	done int // the points done when it closed
}

func (sp *Sprint) drop(id int) {
	sp.ItemIDs = slices.DeleteFunc(sp.ItemIDs, func(x int) bool { return x == id })
}

// sprints are the sprints of the service.
type sprints struct {
	all    []*Sprint
	byID   map[int]*Sprint
	closed []*Sprint // in the order they closed
	nextID int
}

func newSprints() sprints {
	return sprints{byID: map[int]*Sprint{}, nextID: 1}
}

// active is the id of the active sprint, 0 if there is none.
func (s *sprints) active() int {
	for _, sp := range s.all {
		if sp.State == "active" {
			return sp.ID
		}
	}
	return 0
}

func (s *service) sprint(r *http.Request) (*Sprint, error) {
	id, err := strconv.Atoi(r.PathValue("id"))
	if err != nil || s.byID[id] == nil {
		return nil, notFound("no such sprint")
	}
	return s.byID[id], nil
}

func (s *service) createSprint(r *http.Request) (int, any, error) {
	var in struct {
		Name     string `json:"name"`
		Goal     string `json:"goal"`
		Capacity int    `json:"capacity"`
	}
	if err := decode(r, &in); err != nil {
		return 0, nil, err
	}
	if strings.TrimSpace(in.Name) == "" {
		return 0, nil, invalid("name is required")
	}
	if in.Capacity <= 0 {
		return 0, nil, invalid("capacity must be more than 0")
	}
	sp := &Sprint{ID: s.nextID, Name: in.Name, Goal: in.Goal, Capacity: in.Capacity, State: "planned", ItemIDs: []int{}}
	s.nextID++
	s.all = append(s.all, sp)
	s.byID[sp.ID] = sp
	return http.StatusCreated, sp, nil
}

func (s *service) listSprints(r *http.Request) (int, any, error) {
	return http.StatusOK, append([]*Sprint{}, s.all...), nil
}

func (s *service) getSprint(r *http.Request) (int, any, error) {
	sp, err := s.sprint(r)
	if err != nil {
		return 0, nil, err
	}
	return http.StatusOK, sp, nil
}

func (s *service) addItem(r *http.Request) (int, any, error) {
	sp, err := s.sprint(r)
	if err != nil {
		return 0, nil, err
	}
	var in struct {
		ItemID int `json:"item_id"`
	}
	if err := decode(r, &in); err != nil {
		return 0, nil, err
	}
	it, err := s.b.get(in.ItemID)
	if err != nil {
		return 0, nil, err
	}
	switch {
	case sp.State == "closed":
		return 0, nil, conflict("the sprint is closed")
	case it.Status != "ready" && it.Status != "in_progress":
		return 0, nil, conflict("only an item ready or in progress goes into a sprint")
	case it.SprintID != 0:
		return 0, nil, conflict("the item is already in a sprint")
	}
	sum := it.Points
	for _, id := range sp.ItemIDs {
		sum += s.b.items[id].Points
	}
	if sum > sp.Capacity {
		return 0, nil, conflict("the sprint's capacity is " + strconv.Itoa(sp.Capacity) + " points")
	}
	sp.ItemIDs = append(sp.ItemIDs, it.ID)
	it.SprintID = sp.ID
	return http.StatusOK, sp, nil
}

func (s *service) removeItem(r *http.Request) (int, any, error) {
	sp, err := s.sprint(r)
	if err != nil {
		return 0, nil, err
	}
	id, err := strconv.Atoi(r.PathValue("item"))
	if err != nil || !slices.Contains(sp.ItemIDs, id) {
		return 0, nil, notFound("the item is not in this sprint")
	}
	it := s.b.items[id]
	switch {
	case sp.State == "closed":
		return 0, nil, conflict("the sprint is closed")
	case it.Status == "done":
		return 0, nil, conflict("the item is done")
	}
	sp.drop(id)
	it.SprintID = 0
	if it.Status == "in_progress" {
		it.Status = "ready"
	}
	return http.StatusNoContent, nil, nil
}

func (s *service) start(r *http.Request) (int, any, error) {
	sp, err := s.sprint(r)
	if err != nil {
		return 0, nil, err
	}
	if sp.State != "planned" {
		return 0, nil, conflict("the sprint is " + sp.State)
	}
	if s.active() != 0 {
		return 0, nil, conflict("another sprint is active")
	}
	sp.State = "active"
	return http.StatusOK, sp, nil
}

func (s *service) close(r *http.Request) (int, any, error) {
	sp, err := s.sprint(r)
	if err != nil {
		return 0, nil, err
	}
	if sp.State != "active" {
		return 0, nil, conflict("the sprint is " + sp.State)
	}
	var done, back []int
	for _, id := range sp.ItemIDs {
		it := s.b.items[id]
		if it.Status == "done" {
			done = append(done, id)
			sp.done += it.Points
			continue
		}
		back = append(back, id)
		it.SprintID = 0
		it.Status = "ready"
	}
	s.b.toTop(back)
	sp.ItemIDs = append([]int{}, done...)
	sp.State = "closed"
	s.closed = append(s.closed, sp)
	return http.StatusOK, sp, nil
}

func (s *service) velocity(r *http.Request) (int, any, error) {
	n := 3
	if q := r.URL.Query().Get("sprints"); q != "" {
		v, err := strconv.Atoi(q)
		if err != nil || v < 1 {
			return 0, nil, invalid("sprints must be an integer of 1 or more")
		}
		n = v
	}
	last := s.closed[max(0, len(s.closed)-n):]
	v := 0.0
	if len(last) > 0 {
		sum := 0
		for _, sp := range last {
			sum += sp.done
		}
		v = float64(sum) / float64(len(last))
	}
	return http.StatusOK, map[string]any{"velocity": v, "sprints": len(last)}, nil
}
