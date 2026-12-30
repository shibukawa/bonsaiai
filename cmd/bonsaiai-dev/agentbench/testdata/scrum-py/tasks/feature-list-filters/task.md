# Filter the backlog by assignee and by kind

As a developer I want to see only the items assigned to me, and as a product owner only the
bugs (or the chores), without scrolling through the whole backlog.

## What it should do

The backlog list, **`GET /api/products/{id}/items`**, takes two more query parameters:

- **`assignee=ID`**: only the items assigned to the user with that id (`assignee_id` of the
  item). A user with no item, or an id of no user, gives an empty list. A value that is not a
  number is **422** (code `invalid`).
- **`kind=K`**: only the items of that kind, `story`, `bug` or `chore`. Any other kind is
  **422** (code `invalid`).

They combine with each other and with the parameters there are (`status`, `label`, `q`,
`limit`, `offset`): an item is listed when it matches all of them. The order stays the rank
order, and `total` counts the items the filters keep (on every page). Without them the list is
as before.

Example:

    GET /api/products/1/items?kind=bug&assignee=3
      200 {"items": [{"id": 5, "kind": "bug", "assignee_id": 3, ...}], "total": 1, "limit": 50, "offset": 0}
    GET /api/products/1/items?kind=epic
      422 {"error": {"code": "invalid", "message": "...", "field": "kind"}}
