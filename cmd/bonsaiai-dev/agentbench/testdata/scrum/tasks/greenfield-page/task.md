# A product backlog with a web page

Write a small HTTP service that keeps one Scrum team's product backlog (an ordered list of
backlog items) and serves a web page to work with it: a JSON API and, beside it, an HTML page
with its JavaScript and CSS. Go's standard library only; the data is kept in memory. The page
uses no libraries (plain JavaScript, `fetch`).

## The package

- The module is `example.com/scrum` (go.mod is there). Put the code in the module's root
  package, `scrum`.
- `func NewHandler() http.Handler` returns a new service with no data: every call is a new,
  empty backlog. It serves every route below, the page included (put the page's files in the
  program, e.g. with `go:embed` or as string constants). (A `main` is not needed.)

## An item

    {"id": 1, "title": "Log in", "kind": "story", "points": 0, "rank": 1}

- `id`: a positive integer the service gives, never reused.
- `title`: required, not empty (nor only spaces).
- `kind`: `story`, `bug` or `chore`; `story` by default.
- `points`: the estimate: 0 (not estimated, the default) or one of 1, 2, 3, 5, 8, 13, 21.
- `rank`: its place in the backlog, 1 for the top. The ranks of the items are always 1..n
  without gaps. A new item goes to the bottom (rank n+1).

## The API

JSON in and out (`Content-Type: application/json`). Ids in paths are numbers; an id that is not
a number, or of no item, is 404.

**`POST /api/items`** with `{"title": ..., "kind": ..., "points": ...}` (all but `title`
optional): creates an item. **201** and the item.

**`GET /api/items`**: **200** and a JSON array of all items in rank order (`[]` when there are
none).

**`DELETE /api/items/{id}`**: removes the item. **204**, no body. The items below it move up one.

**`POST /api/items/{id}/move`** with `{"rank": N}`: moves the item to rank N, 1 ≤ N ≤ n (else
422). The items between its old place and N shift by one to make room, so the ranks stay 1..n.
For example, with A B C D (ranks 1–4), moving A to 3 gives B C A D; then moving D to 1 gives
D B C A. **200** and the moved item.

Every error has this body, with the status code below; the message is any text that helps a
person:

    {"error": {"code": "...", "message": "..."}}

| status | code | when |
|---|---|---|
| 400 | `bad_request` | the body is not valid JSON |
| 404 | `not_found` | no such item |
| 422 | `invalid` | a field's value is wrong: a missing or empty title, an unknown kind, points not in the list, a rank out of range |

## The page

**`GET /`**: the page, `Content-Type: text/html`. Only `/` itself: another path that is not a
route here is 404. The HTML has:

- `<link rel="stylesheet" href="/style.css">` and `<script src="/app.js"></script>`;
- a form `<form id="new-item">` with `<input name="title">`, a `<select name="kind">` with
  the options `story`, `bug`, `chore` (`<option value="story">` and so on), an
  `<input name="points" type="number">` and a submit button;
- an ordered list `<ol id="backlog">`, which the script fills;
- `<p id="error">`, empty, where the script shows the message of an error.

**`GET /app.js`**: the script, `Content-Type: text/javascript` (or `application/javascript`).
When the page loads, it gets `GET /api/items` with `fetch` and draws the backlog: for each
item, in rank order, an `<li data-id="ID">` in `#backlog` with its title, kind and points and
three buttons: "Up" (`class="up"`), "Down" (`class="down"`), "Delete" (`class="delete"`).

- Submitting `#new-item` does not reload the page: the script sends `POST /api/items` with the
  form's values as JSON (points as a number; an empty points field is 0), clears the title and
  draws the backlog again.
- "Delete" sends `DELETE /api/items/ID`; "Up" and "Down" send `POST /api/items/ID/move` with
  the item's rank minus or plus one (Up on the first item and Down on the last do nothing). Then
  the backlog is drawn again.
- When a request fails, the error's `message` is shown in `#error`; the next request that
  succeeds empties it.

**`GET /style.css`**: the style sheet, `Content-Type: text/css`: anything that makes the list
and its buttons readable.
