# Mark backlog items as blocked

As a product owner I want to flag an item as **blocked** when something outside the team holds
it up (a missing decision, another team's API), with a short reason, so that everybody sees it
on the backlog and nobody closes it by mistake.

## What it should do

Every item gets two new fields in its JSON (wherever an item is returned: create, get, the
backlog list, the status change, ...):

- `"blocked"`: `true` or `false`; a new item is `false`.
- `"blocked_reason"`: a text, `""` when there is none. At most 200 characters (longer is 422);
  spaces around it are trimmed.

They are set with the existing `PATCH /api/items/{id}` (product owner, as for the other fields),
alone or with other fields:

    PATCH /api/items/7 {"blocked": true, "blocked_reason": "Waiting for the payment provider's keys"}
      200 {"id": 7, ..., "blocked": true, "blocked_reason": "Waiting for the payment provider's keys", ...}
    PATCH /api/items/7 {"blocked": false}
      200 {"id": 7, ..., "blocked": false, "blocked_reason": "", ...}

Unblocking an item clears its reason. Changing only the reason keeps the item blocked.

## The rules

- A blocked item cannot be finished: `POST /api/items/{id}/status {"status": "done"}` is **409**
  (the usual error body, code `conflict`) while it is blocked. Once unblocked it can be done as
  before. Other status changes are not affected.

## The backlog list

`GET /api/products/{id}/items` takes `?blocked=true` (only the blocked items) or `?blocked=false`
(only those not blocked), together with the other parameters (status, label, q, limit,
offset); `total` counts what the filter keeps. Any other value of `blocked` is **422** (code
`invalid`).
