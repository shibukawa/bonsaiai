# A product backlog service

Write a small HTTP service that keeps one Scrum team's product backlog: an ordered list of
backlog items. Go's standard library only; the data is kept in memory.

## The package

- The module is `example.com/scrum` (go.mod is there). Put the code in the module's root
  package, `scrum`.
- `func NewHandler() http.Handler` returns a new service with no data: every call is a new,
  empty backlog. It serves every route below. (A `main` is not needed.)

## An item

    {"id": 1, "title": "Log in", "description": "", "kind": "story",
     "status": "new", "points": 0, "rank": 1}

- `id`: a positive integer the service gives, never reused.
- `title`: required, not empty (nor only spaces).
- `description`: any text, `""` by default.
- `kind`: `story`, `bug` or `chore`; `story` by default.
- `status`: `new`, `ready`, `in_progress` or `done`; a new item is `new`.
- `points`: the estimate: 0 (not estimated, the default) or one of 1, 2, 3, 5, 8, 13, 21.
- `rank`: its place in the backlog, 1 for the top. The ranks of the items are always 1..n
  without gaps. A new item goes to the bottom (rank n+1).

## Routes

JSON in and out (`Content-Type: application/json`). Ids in paths are numbers; an id that is not
a number, or of no item, is 404.

**`POST /api/items`** with `{"title": ..., "description": ..., "kind": ..., "points": ...}`
(all but `title` optional): creates an item. **201** and the item.

**`GET /api/items`**: **200** and a JSON array of all items in rank order (`[]` when there are
none). With `?status=S`, only the items of that status, still in rank order; an `S` that is not
one of the four statuses is 422.

**`GET /api/items/{id}`**: **200** and the item.

**`PATCH /api/items/{id}`** with any of `title`, `description`, `kind`, `points`: changes the
fields that are in the body and keeps the others; the values are checked as on create (other
fields in the body are ignored). **200** and the item.

**`DELETE /api/items/{id}`**: removes the item. **204**, no body. It is gone (GET is 404) and
leaves the ranking: the items below it move up one.

**`POST /api/items/{id}/move`** with `{"rank": N}`: moves the item to rank N, 1 ≤ N ≤ n (else
422). The items between its old place and N shift by one to make room, so the ranks stay 1..n.
For example, with A B C D (ranks 1–4), moving A to 3 gives B C A D; then moving D to 1 gives
D B C A. **200** and the moved item.

**`POST /api/items/{id}/status`** with `{"status": S}`: changes the status. Only these changes
are allowed:

| from | to | |
|---|---|---|
| `new` | `ready` | a `story` must be estimated first (points > 0); a bug or a chore need not be |
| `ready` | `in_progress` | |
| `in_progress` | `done` | |
| `done` | `in_progress` | reopened |

Any other change (including to the same status) is 409. An `S` that is not one of the four
statuses is 422. **200** and the item.

## Errors

Every error has this body, with the status code below:

    {"error": {"code": "...", "message": "..."}}

| status | code | when |
|---|---|---|
| 400 | `bad_request` | the body is not valid JSON |
| 404 | `not_found` | no such item |
| 409 | `conflict` | a rule forbids it (a status change) |
| 422 | `invalid` | a field's value is wrong: a missing or empty title, an unknown kind or status, points not in the list, a rank out of range |

The message is any text that helps a person.

## Example

    POST /api/items {"title": "Log in", "points": 3}
      201 {"id": 1, "title": "Log in", "description": "", "kind": "story", "status": "new", "points": 3, "rank": 1}
    POST /api/items {"title": "Crash on save", "kind": "bug"}
      201 {"id": 2, ..., "kind": "bug", "points": 0, "rank": 2}
    POST /api/items/2/move {"rank": 1}
      200 {"id": 2, ..., "rank": 1}
    GET /api/items
      200 [{"id": 2, ..., "rank": 1}, {"id": 1, ..., "rank": 2}]
    POST /api/items/1/status {"status": "done"}
      409 {"error": {"code": "conflict", "message": "new cannot become done"}}
    PATCH /api/items/1 {"points": 4}
      422 {"error": {"code": "invalid", "message": "points must be 0, 1, 2, 3, 5, 8, 13 or 21"}}
