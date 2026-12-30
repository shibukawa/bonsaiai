# A product backlog service with sprints

Write a small HTTP service that keeps one Scrum team's product backlog (an ordered list of
backlog items) and its sprints. Go's standard library only; the data is kept in memory.

## The package

- The module is `example.com/scrum` (go.mod is there). Put the code in the module's root
  package, `scrum`.
- `func NewHandler() http.Handler` returns a new service with no data: every call is a new,
  empty backlog with no sprints. It serves every route below. (A `main` is not needed.)

## An item

    {"id": 1, "title": "Log in", "description": "", "kind": "story",
     "status": "new", "points": 0, "rank": 1, "sprint_id": 0}

- `id`: a positive integer the service gives, never reused.
- `title`: required, not empty (nor only spaces).
- `description`: any text, `""` by default.
- `kind`: `story`, `bug` or `chore`; `story` by default.
- `status`: `new`, `ready`, `in_progress` or `done`; a new item is `new`.
- `points`: the estimate: 0 (not estimated, the default) or one of 1, 2, 3, 5, 8, 13, 21.
- `rank`: its place in the backlog, 1 for the top. Every item has a rank, also those in a sprint;
  the ranks are always 1..n without gaps. A new item goes to the bottom (rank n+1).
- `sprint_id`: the sprint it is in, 0 for none (the default).

## A sprint

    {"id": 1, "name": "Sprint 1", "goal": "Users can log in", "capacity": 20,
     "state": "planned", "item_ids": []}

- `id`: a positive integer the service gives (sprints and items may share numbers).
- `name`: required, not empty (nor only spaces). `goal`: any text.
- `capacity`: the most points the sprint may hold, an integer > 0.
- `state`: `planned` (when created), `active` or `closed`.
- `item_ids`: the ids of the items in it, in the order they were added.

## Item routes

JSON in and out (`Content-Type: application/json`). Ids in paths are numbers; an id that is not
a number, or of no item (no sprint), is 404.

**`POST /api/items`** with `{"title": ..., "description": ..., "kind": ..., "points": ...}`
(all but `title` optional): creates an item. **201** and the item.

**`GET /api/items`**: **200** and a JSON array of all items in rank order (`[]` when there are
none). With `?status=S`, only the items of that status, still in rank order; an `S` that is not
one of the four statuses is 422.

**`GET /api/items/{id}`**: **200** and the item.

**`PATCH /api/items/{id}`** with any of `title`, `description`, `kind`, `points`: changes the
fields that are in the body and keeps the others; the values are checked as on create (other
fields in the body are ignored). **200** and the item.

**`DELETE /api/items/{id}`**: removes the item (also from its sprint). **204**, no body. It is
gone (GET is 404) and leaves the ranking: the items below it move up one.

**`POST /api/items/{id}/move`** with `{"rank": N}`: moves the item to rank N, 1 ≤ N ≤ n (else
422). The items between its old place and N shift by one to make room, so the ranks stay 1..n.
For example, with A B C D (ranks 1–4), moving A to 3 gives B C A D; then moving D to 1 gives
D B C A. **200** and the moved item.

**`POST /api/items/{id}/status`** with `{"status": S}`: changes the status. Only these changes
are allowed:

| from | to | |
|---|---|---|
| `new` | `ready` | a `story` must be estimated first (points > 0); a bug or a chore need not be |
| `ready` | `in_progress` | the item must be in the active sprint |
| `in_progress` | `done` | |
| `done` | `in_progress` | reopened: the item must be in the active sprint |

Any other change (including to the same status) is 409. An `S` that is not one of the four
statuses is 422. **200** and the item.

## Sprint routes

**`POST /api/sprints`** with `{"name": ..., "goal": ..., "capacity": ...}`: creates a planned
sprint. **201** and the sprint.

**`GET /api/sprints`**: **200** and a JSON array of all sprints in the order they were created.
**`GET /api/sprints/{id}`**: **200** and the sprint.

**`POST /api/sprints/{id}/items`** with `{"item_id": N}`: puts the item into the sprint and sets
its `sprint_id`. **200** and the sprint. 404 if there is no such item. 409 if the sprint is
closed, the item is not `ready` or `in_progress`, the item is already in a sprint, or the
points of the sprint's items would then be more than its capacity (exactly the capacity is
allowed).

**`DELETE /api/sprints/{id}/items/{item}`**: takes the item out of the sprint (`sprint_id` 0).
**204**, no body. 404 if the item is not in this sprint; 409 if the item is `done` or the
sprint is closed. An item `in_progress` goes back to `ready`.

**`POST /api/sprints/{id}/start`**: a planned sprint becomes active. 409 if it is not planned or
another sprint is active (one active sprint at a time). **200** and the sprint.

**`POST /api/sprints/{id}/close`**: the active sprint becomes closed. 409 if it is not active.
Its items that are `done` stay in it. The others go back to the backlog: `sprint_id` 0, status
`ready`, and they move to the top of the backlog, in the order they had in it, the rest
shifting down. For example, with A B C D, a sprint holding D and B (both unfinished) closes to
B D A C. **200** and the sprint (its `item_ids` the done items only).

**`GET /api/velocity?sprints=N`**: **200** and `{"velocity": V, "sprints": K}`: V is the mean
of the points done in each of the last N sprints closed (by the time they were closed), K how
many sprints that is. A sprint's points done are the points of its items that were `done` when
it closed. Fewer closed sprints than N: the mean of those there are; none: V and K are 0.
N is 3 when it is not given; an N that is not an integer ≥ 1 is 422. V may have a fraction
(e.g. 6.5).

## Errors

Every error has this body, with the status code below:

    {"error": {"code": "...", "message": "..."}}

| status | code | when |
|---|---|---|
| 400 | `bad_request` | the body is not valid JSON |
| 404 | `not_found` | no such item or sprint |
| 409 | `conflict` | a rule forbids it (a status change, the sprint rules above) |
| 422 | `invalid` | a field's value is wrong: a missing or empty title or name, an unknown kind or status, points not in the list, a capacity ≤ 0, a rank out of range, a bad N |

The message is any text that helps a person.

## Example

    POST /api/items {"title": "Log in", "points": 3}
      201 {"id": 1, "title": "Log in", ..., "status": "new", "points": 3, "rank": 1, "sprint_id": 0}
    POST /api/items/1/status {"status": "ready"}
      200 {"id": 1, ..., "status": "ready", ...}
    POST /api/sprints {"name": "Sprint 1", "goal": "Log in", "capacity": 10}
      201 {"id": 1, "name": "Sprint 1", "goal": "Log in", "capacity": 10, "state": "planned", "item_ids": []}
    POST /api/sprints/1/items {"item_id": 1}
      200 {"id": 1, ..., "item_ids": [1]}
    POST /api/items/1/status {"status": "in_progress"}
      409 {"error": {"code": "conflict", "message": "the item is not in the active sprint"}}
    POST /api/sprints/1/start
      200 {"id": 1, ..., "state": "active", ...}
    POST /api/items/1/status {"status": "in_progress"}   then {"status": "done"}
    POST /api/sprints/1/close
      200 {"id": 1, ..., "state": "closed", "item_ids": [1]}
    GET /api/velocity?sprints=3
      200 {"velocity": 3, "sprints": 1}
